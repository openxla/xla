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

#include "xla/backends/cpu/codegen/tiled/tiled_fusion_emitter.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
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
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/codegen/tiled/tiled_fusion_support.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_api_builder.h"
#include "xla/codegen/kernel_definition.h"
#include "xla/codegen/kernel_spec.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/codegen/tiling/tile.h"
#include "xla/codegen/tiling/tiled_hlo.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/codegen/fusion_emitter.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/service/buffer_assignment.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using llvm::SmallVector;
using ::xla::xtile::BlockLevelParameters;

namespace ge = ::xla::gpu;

constexpr int64_t kCacheLineSize = 64;
constexpr int64_t kMaxVectorTileElements = 512;
constexpr int64_t kMaxExhaustiveCandidates = 4096;
constexpr int64_t kMaxConcreteTilingAttempts = 64;

// Super simple cost model that calculates the total number of cache line hits
// for the tiled computation. This doesn't take into account cache re-use
// between tiles or computation overheads, but it is a quick and easy heuristic
// that seems to give ok results.
// TODO(willfroom): Implement a cost model similar to
// GpuPerformanceModelWithIndexingAnalysis.
struct Candidate {
  SmallVector<int64_t, 4> padded_tile_sizes;
  int64_t cost = 0;
};

int64_t EvaluateSymbolicCost(
    const ge::TilingSpace& space,
    llvm::ArrayRef<const ge::TiledHloInstruction*> costed_instructions,
    llvm::ArrayRef<int64_t> candidate_tile_sizes,
    llvm::SmallVectorImpl<int64_t>& var_values) {
  int64_t num_dims = space.num_dimensions();
  var_values.assign(2 * num_dims, 0);
  for (int64_t i = 0; i < num_dims; ++i) {
    var_values[num_dims + i] = candidate_tile_sizes[i];
  }

  llvm::DenseMap<SymbolicExpr, int64_t> eval_cache;
  int64_t per_tile_cost = 0;

  for (const ge::TiledHloInstruction* inst : costed_instructions) {
    const Shape& shape = inst->hlo()->shape();
    if (ShapeUtil::IsEffectiveScalar(shape)) {
      ++per_tile_cost;
      continue;
    }

    const ge::Tile& tile = inst->tile();
    int64_t minor_dim_idx = LayoutUtil::Minor(shape.layout(), 0);

    // Estimate cost based on touched cache lines: minor-dimension cache lines
    // (accounting for stride) times power-of-two padded non-minor sizes.
    int64_t tile_minor_size = 1;
    int64_t tile_minor_stride = 1;
    int64_t non_minor_size = 1;
    int64_t tile_rank = tile.dim_tiles().size();

    for (int64_t i = 0; i < tile_rank; ++i) {
      int64_t size = tile.dim_tiles()[i].size.Evaluate(var_values, eval_cache);
      int64_t stride =
          tile.dim_tiles()[i].stride.Evaluate(var_values, eval_cache);
      int64_t padded_size = llvm::PowerOf2Ceil(size);

      if (i == minor_dim_idx) {
        tile_minor_size = padded_size;
        tile_minor_stride = stride;
      } else {
        non_minor_size *= padded_size;
      }
    }

    int64_t element_bytes =
        ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());

    // Calculate cache lines touched by the minor dimension.
    // If stride is 0 (broadcast), we touch 1 cache line.
    // If stride is large, we touch at most `tile_minor_size` cache lines.
    int64_t minor_cache_lines = CeilOfRatio(
        tile_minor_size * tile_minor_stride * element_bytes, kCacheLineSize);
    minor_cache_lines = std::max(int64_t{1}, minor_cache_lines);
    minor_cache_lines = std::min(tile_minor_size, minor_cache_lines);

    per_tile_cost += non_minor_size * minor_cache_lines;
  }

  int64_t num_output_tiles = 1;
  for (auto [index, dim] : llvm::enumerate(space.dimensions())) {
    if (dim.type == ge::TilingSpace::DimensionSemantics::kParallel) {
      int64_t val = candidate_tile_sizes[index];
      num_output_tiles *= CeilOfRatio(dim.dimension_size, val);
    }
  }
  return per_tile_cost * num_output_tiles;
}

llvm::SmallVector<const ge::TiledHloInstruction*, 8> CollectCostedInstructions(
    const ge::TiledHloComputation& symbolic_computation,
    const HloFusionInstruction& fusion) {
  absl::flat_hash_set<const HloInstruction*> operands(fusion.operands().begin(),
                                                      fusion.operands().end());
  llvm::SmallVector<const ge::TiledHloInstruction*, 8> result;
  for (const auto* root : symbolic_computation.roots()) {
    result.push_back(root);
  }
  for (const auto* inst : symbolic_computation.instructions()) {
    // Parameter instructions are represented by the fusion's outer operands.
    if (operands.contains(inst->hlo())) {
      result.push_back(inst);
    }
  }
  return result;
}

std::optional<int64_t> MatchTileSizeSymbolId(SymbolicExpr expr,
                                             int64_t num_dims) {
  if (expr.GetType() == SymbolicExprType::kVariable &&
      expr.GetValue() >= num_dims && expr.GetValue() < 2 * num_dims) {
    return expr.GetValue() - num_dims;
  }
  return std::nullopt;
}

bool IsPureProductOfSymbols(SymbolicExpr expr, int64_t num_dims) {
  llvm::SmallVector<SymbolicExpr, 8> stack = {expr};
  while (!stack.empty()) {
    SymbolicExpr cur = stack.pop_back_val();
    if (cur.GetType() == SymbolicExprType::kMul) {
      stack.push_back(cur.GetRHS());
      stack.push_back(cur.GetLHS());
    } else if (cur.GetType() != SymbolicExprType::kConstant &&
               !MatchTileSizeSymbolId(cur, num_dims).has_value()) {
      return false;
    }
  }
  return true;
}

void MarkSymbolsActive(SymbolicExpr expr, int64_t num_dims,
                       llvm::SmallVectorImpl<bool>& active) {
  llvm::DenseSet<VariableID> vars;
  expr.GetUsedVariables(vars);
  for (VariableID v : vars) {
    if (v >= num_dims && v < 2 * num_dims) {
      active[v - num_dims] = true;
    }
  }
}

// Builds per-dimension candidate padded tile sizes for CPU vector tiling. Only
// dimensions that can strictly lower `EvaluateSymbolicCost` get sizes > 1:
// sequential axes, physical minor axes (or the minor suffix of a collapsed
// minor axis up to `kCacheLineSize` bytes), axes with non-monomial tile sizes,
// and per-signature minor suffixes of broadcast-omitted axes sufficient to fill
// `kMaxVectorTileElements`. Every remaining parallel axis only multiplies cost
// by `t * ceil(D / t) / D >= 1` and loses lexicographic ties to `1`, so fixing
// it to `{1}` preserves the exact cost-model optimum without enumerating k^R.
llvm::SmallVector<std::vector<int64_t>, 8> BuildCpuDimTileDomains(
    const ge::TilingSpace& space,
    llvm::ArrayRef<const ge::TiledHloInstruction*> costed_instructions,
    int64_t max_vector_tile_size) {
  const int64_t num_dims = space.num_dimensions();
  SmallVector<ge::TilingSpace::DimensionInfo, 4> dims = space.dimensions();
  llvm::SmallVector<bool, 16> active(num_dims, false);

  for (const auto& dim : dims) {
    if (dim.type == ge::TilingSpace::DimensionSemantics::kSequential &&
        dim.dimension_size > 1) {
      active[dim.id.value()] = true;
    }
  }

  const auto& collapse_constraints =
      space.tile_constraints().collapse_constraints;
  auto mark_minor_expr = [&](SymbolicExpr size_expr, SymbolicExpr stride_expr,
                             int64_t element_bytes) {
    MarkSymbolsActive(stride_expr, num_dims, active);
    if (size_expr.GetType() == SymbolicExprType::kMul &&
        IsPureProductOfSymbols(size_expr, num_dims)) {
      llvm::DenseSet<VariableID> vars;
      size_expr.GetUsedVariables(vars);
      for (const auto& cc : collapse_constraints) {
        if (cc.slots.size() != vars.size()) {
          continue;
        }
        bool matches = true;
        for (const auto& slot : cc.slots) {
          if (slot.dim_id < 0 || !vars.contains(num_dims + slot.dim_id)) {
            matches = false;
            break;
          }
        }
        if (!matches) {
          continue;
        }
        int64_t covered_bytes = std::max<int64_t>(1, element_bytes);
        for (int k = static_cast<int>(cc.slots.size()) - 1; k >= 0; --k) {
          const auto& slot = cc.slots[k];
          active[slot.dim_id] = true;
          if (slot.dim_size <= 0 || !llvm::isPowerOf2_64(slot.dim_size) ||
              slot.dim_size > max_vector_tile_size) {
            break;
          }
          covered_bytes *= slot.dim_size;
          if (covered_bytes >= kCacheLineSize) {
            break;
          }
        }
        return;
      }
    }
    MarkSymbolsActive(size_expr, num_dims, active);
  };

  std::vector<std::vector<int>> omitted_by(num_dims);
  for (int inst_idx = 0;
       inst_idx < static_cast<int>(costed_instructions.size()); ++inst_idx) {
    const ge::TiledHloInstruction* inst = costed_instructions[inst_idx];
    const Shape& shape = inst->hlo()->shape();
    if (ShapeUtil::IsEffectiveScalar(shape)) {
      for (int64_t d = 0; d < num_dims; ++d) {
        if (dims[d].type == ge::TilingSpace::DimensionSemantics::kParallel &&
            dims[d].dimension_size > 1) {
          omitted_by[d].push_back(inst_idx);
        }
      }
      continue;
    }

    const ge::Tile& tile = inst->tile();
    int64_t minor_dim_idx = LayoutUtil::Minor(shape.layout(), 0);
    int64_t element_bytes =
        ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
    llvm::DenseSet<VariableID> all_vars;
    llvm::DenseSet<SymbolicExpr> visited;
    for (int64_t i = 0; i < static_cast<int64_t>(tile.dim_tiles().size());
         ++i) {
      const ge::DimTile& dt = tile.dim_tiles()[i];
      dt.size.GetUsedVariables(all_vars, visited);
      if (i == minor_dim_idx) {
        mark_minor_expr(dt.size, dt.stride, element_bytes);
      } else if (!IsPureProductOfSymbols(dt.size, num_dims)) {
        MarkSymbolsActive(dt.size, num_dims, active);
      }
    }
    for (int64_t d = 0; d < num_dims; ++d) {
      if (dims[d].type == ge::TilingSpace::DimensionSemantics::kParallel &&
          dims[d].dimension_size > 1 && !all_vars.contains(num_dims + d)) {
        omitted_by[d].push_back(inst_idx);
      }
    }
  }

  absl::flat_hash_map<std::vector<int>, int64_t> sig_capacity;
  for (int64_t d = num_dims - 1; d >= 0; --d) {
    if (active[d] || omitted_by[d].empty()) {
      continue;
    }
    auto [it, inserted] = sig_capacity.try_emplace(omitted_by[d], 1);
    if (it->second >= kMaxVectorTileElements) {
      continue;
    }
    int64_t max_dim_tile = std::min<int64_t>(
        max_vector_tile_size,
        std::max<int64_t>(1, llvm::PowerOf2Ceil(dims[d].dimension_size)));
    if (max_dim_tile > 1) {
      active[d] = true;
      it->second *= max_dim_tile;
    }
  }

  llvm::SmallVector<std::vector<int64_t>, 8> domains;
  domains.reserve(num_dims);
  for (int64_t d = 0; d < num_dims; ++d) {
    if (dims[d].type == ge::TilingSpace::DimensionSemantics::kReplica) {
      continue;
    }
    int64_t dim_size = dims[d].dimension_size;
    if (dim_size == 0) {
      domains.push_back({0});
      continue;
    }
    if (!active[d] || dim_size == 1 || max_vector_tile_size <= 1) {
      domains.push_back({1});
      continue;
    }
    int64_t cap =
        std::min<int64_t>(max_vector_tile_size, llvm::PowerOf2Ceil(dim_size));
    std::vector<int64_t> values;
    for (int64_t ts = 1; ts <= cap; ts *= 2) {
      values.push_back(ts);
    }
    domains.push_back(std::move(values));
  }
  return domains;
}

// Beam search fallback when a fusion has many distinct active minor axes (e.g.
// many differently transposed inputs) so exhaustive streaming exceeds
// `kMaxExhaustiveCandidates`. Evaluates O(log(512) * W * R) candidates.
std::vector<Candidate> RunBeamTileSearch(
    const ge::TilingSpace& space,
    llvm::ArrayRef<const ge::TiledHloInstruction*> costed_instructions,
    llvm::ArrayRef<std::vector<int64_t>> domains,
    llvm::SmallVectorImpl<int64_t>& var_values) {
  constexpr size_t kBeamWidth = 16;
  const int64_t num_search_dims = domains.size();
  const auto& constraints = space.tile_constraints();
  std::vector<Candidate> evaluated;
  if (constraints.unsatisfiable) {
    return evaluated;
  }

  SmallVector<int64_t, 4> start(num_search_dims, 1);
  for (int64_t d = 0; d < num_search_dims; ++d) {
    start[d] = domains[d].front();
  }
  auto cmp = [](const Candidate& a, const Candidate& b) {
    return a.cost != b.cost ? a.cost < b.cost
                            : a.padded_tile_sizes < b.padded_tile_sizes;
  };

  absl::flat_hash_set<std::vector<int64_t>> seen;
  seen.insert(std::vector<int64_t>(start.begin(), start.end()));
  int64_t start_cost =
      EvaluateSymbolicCost(space, costed_instructions, start, var_values);
  if (constraints.IsSatisfiedBy(space, start, /*pad_to_power_of_two=*/true)) {
    evaluated.push_back({start, start_cost});
  }
  std::vector<Candidate> frontier = {{std::move(start), start_cost}};

  for (int step = 0; step < 9 && !frontier.empty(); ++step) {
    std::vector<Candidate> next_frontier;
    for (const Candidate& base : frontier) {
      int64_t base_prod = 1;
      for (int64_t v : base.padded_tile_sizes) {
        base_prod *= std::max<int64_t>(1, v);
      }
      for (int64_t d = 0; d < num_search_dims; ++d) {
        if (domains[d].size() <= 1) {
          continue;
        }
        int64_t cur = base.padded_tile_sizes[d];
        for (int64_t cand_v : domains[d]) {
          if (cand_v <= cur) {
            continue;
          }
          int64_t new_prod = (base_prod / std::max<int64_t>(1, cur)) * cand_v;
          if (new_prod > kMaxVectorTileElements) {
            break;
          }
          SmallVector<int64_t, 4> next = base.padded_tile_sizes;
          next[d] = cand_v;
          if (!seen.insert(std::vector<int64_t>(next.begin(), next.end()))
                   .second) {
            break;
          }
          int64_t cost = EvaluateSymbolicCost(space, costed_instructions, next,
                                              var_values);
          if (constraints.IsSatisfiedBy(space, next,
                                        /*pad_to_power_of_two=*/true)) {
            evaluated.push_back({next, cost});
          }
          next_frontier.push_back({std::move(next), cost});
          break;
        }
      }
    }
    absl::c_sort(next_frontier, cmp);
    if (next_frontier.size() > kBeamWidth) {
      next_frontier.resize(kBeamWidth);
    }
    frontier = std::move(next_frontier);
  }
  return evaluated;
}

absl::StatusOr<KernelDefinition<MlirKernelSource>> CreateTiledKernelDefinition(
    mlir::MLIRContext& context, const HloFusionInstruction& fusion,
    const BufferAssignment* buffer_assignment, absl::string_view name,
    int64_t num_work_groups, mlir::OwningOpRef<mlir::ModuleOp> module) {
  VLOG(8) << "num_work_groups: " << num_work_groups;
  module->setName(absl::StrCat("__compute_module", "_", name));

  module->getOperation()->setAttr(
      xla::CpuMemoryRegionNameAttr::name,
      mlir::StringAttr::get(
          &context, BuildModuleMemoryRegionName("tiled_emitter", &fusion)));

  WorkDimensions work_dimensions;
  work_dimensions.num_work_groups.x = num_work_groups;
  ABSL_ASSIGN_OR_RETURN(KernelSpec kernel_spec,
                        emitters::GetKernelSpec(name, fusion, buffer_assignment,
                                                work_dimensions));
  return KernelDefinition<MlirKernelSource>(
      std::move(kernel_spec), MlirKernelSource(std::move(module)));
}

int64_t GetVectorWidthBits(const DebugOptions& debug_options) {
  TargetMachineOptions target_machine_options(debug_options);
  bool has_avx512 = absl::c_any_of(
      target_machine_options.enabled_features(), [](absl::string_view feature) {
        return absl::StrContains(feature, "avx512");
      });
  int64_t prefer_vector_width = debug_options.xla_cpu_prefer_vector_width();
  if (prefer_vector_width <= 0) {
    prefer_vector_width = 256;
  }
  return std::min<int64_t>(prefer_vector_width, has_avx512 ? 512 : 256);
}

const HloInstruction* FindSingleTiledDot(const HloFusionInstruction& fusion) {
  const HloInstruction* dot = nullptr;
  for (const HloInstruction* inst : fusion.fused_instructions()) {
    if (inst->opcode() == HloOpcode::kDot) {
      if (dot != nullptr || !IsSupportedTiledDot(*inst)) {
        return nullptr;
      }
      dot = inst;
    }
  }
  return dot;
}

int64_t ComputeFreeDimSize(const Shape& shape,
                           absl::Span<const int64_t> batch_dims,
                           absl::Span<const int64_t> contracting_dims) {
  int64_t free_size = 1;
  for (int64_t dim : GetNonContractingDims(shape.dimensions().size(),
                                           contracting_dims, batch_dims)) {
    free_size *= shape.dimensions(dim);
  }
  return free_size;
}

// Ports the GEMV and GEMM tile-size heuristics from `DotOpEmitter`:
//  - GEMV: `tile_b = 1`, swapping `(8, V_acc)` vs `(V_acc, 8)` by matrix minor
//    layout.
//  - GEMM: `tile_b = 1`, `[8, V_acc]` output tiles reducing over `tile_k = 8`
//    (rounding `DotOpEmitter`'s `(11, 9, 1 vector)` down to powers of two).
SmallVector<int64_t, 4> GetDotTileSizes(
    const HloInstruction& dot,
    const ge::TiledHloComputation& symbolic_computation,
    int64_t vector_width_bits) {
  const ge::TilingSpace& tiling_space = symbolic_computation.tiling_space();
  const Shape& lhs_shape = dot.operand(0)->shape();
  const Shape& rhs_shape = dot.operand(1)->shape();
  const DotDimensionNumbers& dnums = dot.dot_dimension_numbers();
  int64_t num_batch = dnums.lhs_batch_dimensions_size();
  int64_t lhs_non_contracting_count = lhs_shape.dimensions().size() -
                                      num_batch -
                                      dnums.lhs_contracting_dimensions_size();
  int64_t rhs_non_contracting_count = rhs_shape.dimensions().size() -
                                      num_batch -
                                      dnums.rhs_contracting_dimensions_size();

  int64_t lhs_free_size =
      ComputeFreeDimSize(lhs_shape, dnums.lhs_batch_dimensions(),
                         dnums.lhs_contracting_dimensions());
  int64_t rhs_free_size =
      ComputeFreeDimSize(rhs_shape, dnums.rhs_batch_dimensions(),
                         dnums.rhs_contracting_dimensions());

  // Locate the root tiling-space dimensions that feed the dot's M and N axes
  // directly from the symbolic tile of `dot`, so all batch dimensions stay at 1
  // even when a transpose or reshape epilogue reorders the fusion root.
  std::optional<int64_t> m_dim_id;
  std::optional<int64_t> n_dim_id;
  const int64_t num_dims = tiling_space.num_dimensions();
  for (const ge::TiledHloInstruction* inst :
       symbolic_computation.instructions()) {
    if (inst->hlo() != &dot) {
      continue;
    }
    llvm::ArrayRef<ge::DimTile> dot_dims = inst->tile().dim_tiles();
    int64_t m_pos = num_batch;
    int64_t n_pos = num_batch + lhs_non_contracting_count;
    if (lhs_non_contracting_count == 1 &&
        m_pos < static_cast<int64_t>(dot_dims.size())) {
      m_dim_id = MatchTileSizeSymbolId(dot_dims[m_pos].size, num_dims);
    }
    if (rhs_non_contracting_count == 1 &&
        n_pos < static_cast<int64_t>(dot_dims.size())) {
      n_dim_id = MatchTileSizeSymbolId(dot_dims[n_pos].size, num_dims);
    }
    break;
  }

  PrimitiveType dtype = dot.shape().element_type();
  int64_t bit_width = primitive_util::BitWidth(dtype);
  // Size tiles by the accumulator bit width (`BF16`/`F16` accumulate in `F32`)
  // so accumulator rows fit in a single SIMD register and K-minor GEMVs stay
  // within `HoistGemvReductionPass`'s 8-register cap. Cap at 16 so
  // `8x16`/`16x8` transposes stay on `LowerVector2DTransposeOp`.
  int64_t acc_bit_width = primitive_util::IsFloatingPointType(dtype)
                              ? std::max<int64_t>(bit_width, 32)
                              : bit_width;
  int64_t vector_width_elems =
      std::clamp<int64_t>(vector_width_bits / acc_bit_width, 1, 16);

  int64_t tile_m;
  int64_t tile_n;
  int64_t tile_k;
  if (lhs_free_size == 1 || rhs_free_size == 1) {
    bool is_lhs_vector = lhs_free_size == 1 && rhs_free_size > 1;
    const Shape& matrix_shape = is_lhs_vector ? rhs_shape : lhs_shape;
    int64_t matrix_contracting_dim = is_lhs_vector
                                         ? dnums.rhs_contracting_dimensions(0)
                                         : dnums.lhs_contracting_dimensions(0);
    bool is_k_minor =
        LayoutUtil::Minor(matrix_shape.layout(), 0) == matrix_contracting_dim;
    constexpr int64_t kGemvTilingFactor = 8;
    int64_t tile_free = is_k_minor ? kGemvTilingFactor : vector_width_elems;
    tile_m = tile_free;
    tile_n = tile_free;
    tile_k = is_k_minor ? vector_width_elems : kGemvTilingFactor;
  } else {
    constexpr int64_t kGemmTileM = 8;
    constexpr int64_t kGemmTileK = 8;
    tile_m = kGemmTileM;
    tile_n = vector_width_elems;
    tile_k = kGemmTileK;
  }

  SmallVector<int64_t, 4> tile_sizes;
  tile_sizes.reserve(num_dims);
  for (const auto& dim : tiling_space.dimensions()) {
    if (dim.type == ge::TilingSpace::DimensionSemantics::kReplica) {
      continue;
    }
    int64_t dim_pow2 =
        std::max<int64_t>(1, llvm::PowerOf2Ceil(dim.dimension_size));
    if (dim.type == ge::TilingSpace::DimensionSemantics::kSequential) {
      tile_sizes.push_back(std::min<int64_t>(tile_k, dim_pow2));
    } else if (dim.dimension_size == 1) {
      tile_sizes.push_back(1);
    } else if (m_dim_id.has_value() && dim.id.value() == *m_dim_id) {
      tile_sizes.push_back(std::min<int64_t>(tile_m, dim_pow2));
    } else if (n_dim_id.has_value() && dim.id.value() == *n_dim_id) {
      tile_sizes.push_back(std::min<int64_t>(tile_n, dim_pow2));
    } else {
      tile_sizes.push_back(1);
    }
  }
  return tile_sizes;
}

absl::StatusOr<ge::TiledHloComputation> GetTiledHloComputation(
    mlir::MLIRContext& context, const HloFusionInstruction& fusion,
    std::optional<BlockLevelParameters> block_level_parameters) {
  ABSL_RETURN_IF_ERROR(VerifyTensorRanks(fusion));

  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(&fusion);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ge::TilingSpace> tiling_space,
                        ge::TilingSpace::Create(*fusion_adaptor, &context));

  const DebugOptions& debug_options =
      fusion.GetModule()->config().debug_options();
  int64_t vector_width = GetVectorWidthBits(debug_options);

  const bool enable_same_shape_multi_output_fusion =
      debug_options
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion();
  auto try_concrete_tiling = [&](const ge::TilingSpace& base_space,
                                 llvm::ArrayRef<int64_t> padded_tile_sizes)
      -> absl::StatusOr<ge::TiledHloComputation> {
    std::unique_ptr<ge::TilingSpace> concrete_space = base_space.Clone();
    ABSL_RETURN_IF_ERROR(concrete_space->AssignTileSizes(padded_tile_sizes));
    ABSL_ASSIGN_OR_RETURN(ge::TiledHloComputation tiled_computation,
                          ge::TiledHloComputation::Tile(
                              *fusion_adaptor, std::move(concrete_space)));
    tiled_computation.Simplify();
    tiled_computation.SortInstructionsPostOrder();
    return tiled_computation;
  };

  if (block_level_parameters.has_value()) {
    ABSL_ASSIGN_OR_RETURN(llvm::SmallVector<int64_t> tile_sizes,
                          xtile::GetTilingSpaceConcreteSizes(
                              *tiling_space, *block_level_parameters,
                              enable_same_shape_multi_output_fusion));
    auto padded = xla::xtile::GetPaddedTileSizes(tile_sizes);
    if (auto tiled = try_concrete_tiling(*tiling_space, padded); tiled.ok()) {
      return tiled;
    }
    return absl::NotFoundError(absl::StrCat(
        "No valid tiled search candidates found for: ", fusion.name()));
  }

  // 1. Construct the symbolic tiled computation once (also recording flat
  // reshape constraints on its TilingSpace).
  std::unique_ptr<ge::TilingSpace> base_tiling_space = tiling_space->Clone();
  ABSL_ASSIGN_OR_RETURN(
      ge::TiledHloComputation symbolic_computation,
      ge::TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  if (const HloInstruction* tiled_dot = FindSingleTiledDot(fusion)) {
    // Intentionally try only the dot-specific register tile sizes (falling back
    // to the loop emitter if fused ops reject them) rather than enumerating
    // generic candidates whose cost model is dot-unaware.
    SmallVector<int64_t, 4> dot_sizes =
        GetDotTileSizes(*tiled_dot, symbolic_computation, vector_width);
    auto padded = xla::xtile::GetPaddedTileSizes(dot_sizes);
    if (auto tiled = try_concrete_tiling(*base_tiling_space, padded);
        tiled.ok()) {
      return tiled;
    }
    return absl::NotFoundError(absl::StrCat(
        "No valid tiled search candidates found for: ", fusion.name()));
  }

  // 2. Build active-dimension domains and stream pruned candidates directly
  // into cost evaluation (falling back to beam search if a fusion has so many
  // distinct active axes that exhaustive search hits the cap).
  const ge::TilingSpace& sym_space = symbolic_computation.tiling_space();
  int64_t max_vector_tile_size = std::max<int64_t>(1, vector_width / 32);
  auto costed_instructions =
      CollectCostedInstructions(symbolic_computation, fusion);
  auto domains = BuildCpuDimTileDomains(sym_space, costed_instructions,
                                        max_vector_tile_size);

  llvm::SmallVector<int, 16> dim_id_to_domain(sym_space.num_dimensions(), -1);
  int domain_idx = 0;
  for (const auto& dim : sym_space.dimensions()) {
    if (dim.type != ge::TilingSpace::DimensionSemantics::kReplica) {
      dim_id_to_domain[dim.id.value()] = domain_idx++;
    }
  }

  ge::TilingSpace::TilingSearchOptions search_options;
  search_options.max_padded_tile_elements = kMaxVectorTileElements;
  search_options.constraints = &sym_space.tile_constraints();
  search_options.pad_to_power_of_two = true;
  search_options.max_candidates = kMaxExhaustiveCandidates + 1;

  std::vector<Candidate> evaluated_candidates;
  llvm::SmallVector<int64_t, 16> var_values;
  bool truncated = false;
  ABSL_RETURN_IF_ERROR(sym_space.ForEachValidTiling(
      [&](const ge::TilingSpace::DimensionInfo& dim)
          -> absl::StatusOr<std::vector<int64_t>> {
        return domains[dim_id_to_domain[dim.id.value()]];
      },
      search_options,
      [&](llvm::ArrayRef<int64_t> padded_tile_sizes) {
        if (static_cast<int64_t>(evaluated_candidates.size()) >=
            kMaxExhaustiveCandidates) {
          truncated = true;
          return false;
        }
        int64_t cost = EvaluateSymbolicCost(sym_space, costed_instructions,
                                            padded_tile_sizes, var_values);
        VLOG(2) << "Candidate: {" << absl::StrJoin(padded_tile_sizes, ", ")
                << "} cost: " << cost;
        evaluated_candidates.push_back(
            {SmallVector<int64_t, 4>(padded_tile_sizes.begin(),
                                     padded_tile_sizes.end()),
             cost});
        return true;
      }));

  if (truncated) {
    evaluated_candidates =
        RunBeamTileSearch(sym_space, costed_instructions, domains, var_values);
  }

  absl::c_sort(evaluated_candidates,
               [](const Candidate& a, const Candidate& b) {
                 if (a.cost != b.cost) {
                   return a.cost < b.cost;
                 }
                 return a.padded_tile_sizes < b.padded_tile_sizes;
               });

  // 3. Try to tile candidates in order of increasing cost, with a bounded
  // attempt budget plus an all-ones fallback for non-reshape rejections.
  const size_t attempt_limit =
      std::min<size_t>(evaluated_candidates.size(), kMaxConcreteTilingAttempts);
  for (size_t i = 0; i < attempt_limit; ++i) {
    const Candidate& candidate = evaluated_candidates[i];
    VLOG(2) << "Trying candidate " << i << ": {"
            << absl::StrJoin(candidate.padded_tile_sizes, ", ")
            << "} cost: " << candidate.cost;
    auto tiled_computation =
        try_concrete_tiling(*base_tiling_space, candidate.padded_tile_sizes);
    if (tiled_computation.ok()) {
      VLOG(2) << "  Tiling succeeded! Winner picked.";
      return std::move(*tiled_computation);
    }
    VLOG(2) << "  Tiling failed: " << tiled_computation.status();
  }
  if (evaluated_candidates.size() > attempt_limit) {
    SmallVector<int64_t, 4> unit_tiles(domains.size(), 1);
    for (size_t d = 0; d < domains.size(); ++d) {
      unit_tiles[d] = domains[d].front();
    }
    if (auto tiled = try_concrete_tiling(*base_tiling_space, unit_tiles);
        tiled.ok()) {
      return std::move(*tiled);
    }
  }

  return absl::NotFoundError(absl::StrCat(
      "No valid tiled search candidates found for: ", fusion.name()));
}

absl::StatusOr<KernelDefinition<MlirKernelSource>> EmitTiledFusionKernelImpl(
    mlir::MLIRContext& context, const HloFusionInstruction& fusion,
    const BufferAssignment* buffer_assignment, absl::string_view name,
    int64_t num_work_groups, const ge::TiledHloComputation& tiled_computation) {
  const ge::TilingSpace& tiling_space = tiled_computation.tiling_space();
  int64_t num_parallel_tiles = 1;
  for (const auto& dim : tiling_space.dimensions()) {
    if (dim.type == ge::TilingSpace::DimensionSemantics::kParallel) {
      CHECK(dim.tile_size.has_value());
      num_parallel_tiles *= CeilOfRatio(dim.dimension_size, *dim.tile_size);
    }
  }
  num_work_groups = std::max<int64_t>(num_work_groups, 1);
  int64_t num_tiles_per_pid =
      std::max<int64_t>(1, CeilOfRatio(num_parallel_tiles, num_work_groups));
  int64_t num_used_work_groups =
      std::max<int64_t>(1, CeilOfRatio(num_parallel_tiles, num_tiles_per_pid));
  VLOG(2) << "num_parallel_tiles: " << num_parallel_tiles;
  VLOG(2) << "num_work_groups: " << num_work_groups;
  VLOG(2) << "num_used_work_groups: " << num_used_work_groups;
  ABSL_ASSIGN_OR_RETURN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      xtile::EmitXTileModule(name, fusion, tiled_computation, context,
                             /*collective_spec=*/{},
                             /*gpu_cc=*/std::nullopt,
                             /*num_tiles_per_pid=*/num_tiles_per_pid,
                             /*is_cpu=*/true));
  return CreateTiledKernelDefinition(context, fusion, buffer_assignment, name,
                                     num_used_work_groups, std::move(module));
}

}  // namespace

TiledEmissionResult EmitTiledFusionKernel(
    mlir::MLIRContext& context, const HloFusionInstruction& fusion,
    const BufferAssignment* buffer_assignment, absl::string_view name,
    int64_t num_work_groups,
    std::optional<BlockLevelParameters> block_level_parameters) {
  VLOG(2) << "EmitTiledFusionKernel called for fusion: " << fusion.name();
  // If the block level params are set, we assume that the caller has already
  // verified that the fusion is supported by the tiled emitter.
  if (!block_level_parameters.has_value()) {
    absl::Status supported_status = CheckTiledFusionSupported(fusion);
    VLOG(2) << "  CheckTiledFusionSupported: " << supported_status;
    if (!supported_status.ok()) {
      return {absl::UnimplementedError(
                  "Fusion is not supported by the tiled CPU emitter."),
              /*tiling_succeeded=*/false};
    }
  }
  absl::StatusOr<ge::TiledHloComputation> tiled_computation =
      GetTiledHloComputation(context, fusion, block_level_parameters);
  if (!tiled_computation.ok()) {
    return {tiled_computation.status(), /*tiling_succeeded=*/false};
  }
  return {EmitTiledFusionKernelImpl(context, fusion, buffer_assignment, name,
                                    num_work_groups, *tiled_computation),
          /*tiling_succeeded=*/true};
}

}  // namespace xla::cpu
