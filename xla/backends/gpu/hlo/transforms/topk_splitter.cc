/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/topk_splitter.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/codegen/triton/triton_topk_config.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/triton_emitter_constraints.h"
#include "xla/backends/gpu/hlo/transforms/topk_rewriter_triton.h"
#include "xla/backends/gpu/hlo/utils/triton_topk.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

constexpr size_t kRequiredAlignment = 1024;
constexpr size_t kMaximumBatchSize = 1024;

// S32 iotas and offsets can address indices 0 through 2^31 - 1.
constexpr int64_t kMaxS32Extent = int64_t{1} << 31;

// All ROCm targets currently use the chunk bounds tuned on MI350.
// Shorter bitonic chunks expose more parallelism, but splitting a small
// candidate row again costs an extra kernel launch.
const TritonTopKConfig* GetTritonTopKConfig(
    const std::optional<se::DeviceDescription>& device_info) {
  static constexpr TritonTopKConfig kMi350Config{
      .initial_chunk_bound = 4096,
      .max_bitonic_row_length = 4096,
      .max_bitonic_candidate_row_length = 2048,
      .large_tile_k = 64,
      .small_k_chunk_bound = 512,
      .large_k_chunk_bound = 1024,
  };
  if (!device_info || !device_info->gpu_compute_capability().IsRocm()) {
    return nullptr;
  }
  return &kMi350Config;
}

// Return zero to keep the row whole. Balancing the chunks can give a
// smaller length than the bound, e.g. 100000 / 25 = 4000.
int64_t TritonChunkBound(int64_t n, int64_t k, int64_t max_bitonic_row_length,
                         const TritonTopKConfig& config) {
  const uint64_t tile_k = absl::bit_ceil(static_cast<uint64_t>(k));
  if (tile_k >= TritonTopKConfig::kMinBitonicTileK &&
      n > max_bitonic_row_length) {
    return tile_k >= config.large_tile_k ? config.large_k_chunk_bound
                                         : config.small_k_chunk_bound;
  }
  if (n <= kMaxTopKInputTileNumElements) {
    return 0;
  }
  // Increase the bound as needed to limit the merge width.
  int64_t bound = config.initial_chunk_bound;
  while (bound < kMaxTopKInputTileNumElements &&
         CeilOfRatio(n, bound) * k > kMaxTopKInputTileNumElements) {
    bound *= 2;
  }
  return bound;
}

// The lowest `type` value in the total order: all bits set, a negative NaN.
absl::StatusOr<HloInstruction*> MakeLowestTotalOrderConstant(
    HloComputation* comp, PrimitiveType type) {
  Literal all_bits_set = primitive_util::BitWidth(type) == 16
                             ? LiteralUtil::CreateR0<uint16_t>(0xFFFF)
                             : LiteralUtil::CreateR0<uint32_t>(0xFFFFFFFF);
  ABSL_ASSIGN_OR_RETURN(Literal lowest, all_bits_set.BitcastConvert(
                                            ShapeUtil::MakeScalarShape(type)));
  return comp->AddInstruction(
      HloInstruction::CreateConstant(std::move(lowest)));
}

// A "TopK" custom call of the `k` largest along the last dimension of `input`,
// with the backend config and metadata of `topk`.
HloInstruction* AddTopKLike(HloCustomCallInstruction* topk,
                            HloInstruction* input, int64_t k,
                            HloComputation* comparator) {
  std::vector<int64_t> dims(input->shape().dimensions().begin(),
                            input->shape().dimensions().end());
  dims.back() = k;
  HloInstruction* call =
      input->parent()->AddInstruction(HloInstruction::CreateCustomCall(
          ShapeUtil::MakeTupleShape(
              {ShapeUtil::MakeShape(input->shape().element_type(), dims),
               ShapeUtil::MakeShape(S32, dims)}),
          {input}, comparator, "TopK", topk->raw_backend_config_string()));
  call->set_metadata(topk->metadata());
  return call;
}

// One level of the split, from the input row toward the final merge.
struct SplitLevel {
  int64_t num_chunks;
  int64_t chunk_length;
};

// Plan all chunk calls and the final merge before creating any HLO. A later
// merge can require more registers than the chunks that feed it.
std::vector<SplitLevel> PlanTritonSplit(
    const HloCustomCallInstruction& topk, int64_t batch,
    const se::DeviceDescription& device_info, const TritonTopKConfig& config) {
  const Shape& input = topk.operand(0)->shape();
  const int64_t k = topk.shape().tuple_shapes(0).dimensions().back();
  int64_t n = input.dimensions().back();
  std::vector<SplitLevel> plan;
  while (true) {
    const int64_t bound =
        TritonChunkBound(n, k,
                         plan.empty() ? config.max_bitonic_row_length
                                      : config.max_bitonic_candidate_row_length,
                         config);
    if (bound == 0) {
      break;
    }
    const int64_t num_chunks = CeilOfRatio(n, bound);
    const int64_t chunk_length = CeilOfRatio(n, num_chunks);
    const Shape chunk = ShapeUtil::MakeShape(input.element_type(),
                                             {batch, num_chunks, chunk_length});
    if (!IsTritonTopKCandidate(topk, device_info, &chunk)) {
      return {};
    }
    plan.push_back({num_chunks, chunk_length});
    n = num_chunks * k;
  }
  if (!plan.empty()) {
    const Shape merge = ShapeUtil::MakeShape(input.element_type(), {batch, n});
    if (!IsTritonTopKCandidate(topk, device_info, &merge)) {
      return {};
    }
  }
  return plan;
}

// Split each row, select from the chunk winners and recover original column
// indices. Within each chunk, ties retain index order. The stable merge
// visits chunks in their original order, so the lower index wins across
// chunks too. Real elements precede equal padding values.
absl::StatusOr<HloInstruction*> SplitForTriton(
    HloCustomCallInstruction* topk, int64_t batch,
    absl::Span<const SplitLevel> plan, HloComputation* comparator) {
  const auto [num_chunks, chunk_length] = plan.front();
  const Shape& data_shape = topk->operand(0)->shape();
  const int64_t n = data_shape.dimensions().back();
  const int64_t k = topk->shape().tuple_shapes(0).dimensions().back();
  HloComputation* comp = topk->parent();
  const PrimitiveType type = data_shape.element_type();
  HloInstruction* input = topk->mutable_operand(0);
  if (data_shape.dimensions().size() != 2) {
    ABSL_ASSIGN_OR_RETURN(input, MakeReshapeHlo({batch, n}, input));
  }
  if (num_chunks * chunk_length > n) {
    ABSL_ASSIGN_OR_RETURN(HloInstruction * lowest,
                          MakeLowestTotalOrderConstant(comp, type));
    PaddingConfig padding = MakeNoPaddingConfig(2);
    padding.mutable_dimensions(1)->set_edge_padding_high(
        num_chunks * chunk_length - n);
    ABSL_ASSIGN_OR_RETURN(input, MakePadHlo(input, lowest, padding));
  }
  // The chunks keep a dimension of their own: for a batch > 1, a reshape to
  // [batch * num_chunks, chunk_length] is one that symbolic tiling rejects
  // (kGeneric), so the pad and other producers could not be fused into the
  // chunk TopK.
  ABSL_ASSIGN_OR_RETURN(
      input, MakeReshapeHlo({batch, num_chunks, chunk_length}, input));
  HloInstruction* chunk_topk = AddTopKLike(topk, input, k, comparator);

  ABSL_ASSIGN_OR_RETURN(HloInstruction * candidates,
                        MakeGetTupleElementHlo(chunk_topk, 0));
  ABSL_ASSIGN_OR_RETURN(candidates,
                        MakeReshapeHlo({batch, num_chunks * k}, candidates));
  // Indices in the chunk to indices in the row.
  ABSL_ASSIGN_OR_RETURN(HloInstruction * candidate_indices,
                        MakeGetTupleElementHlo(chunk_topk, 1));
  const Shape offsets_shape = candidate_indices->shape();
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * offsets,
      MakeBinaryHlo(
          HloOpcode::kMultiply, MakeIotaHlo(comp, offsets_shape, 1),
          MakeBroadcastHlo(MakeR0ConstantHlo<int32_t>(
                               comp, static_cast<int32_t>(chunk_length)),
                           /*broadcast_dimensions=*/{}, offsets_shape)));
  ABSL_ASSIGN_OR_RETURN(
      candidate_indices,
      MakeBinaryHlo(HloOpcode::kAdd, candidate_indices, offsets));
  ABSL_ASSIGN_OR_RETURN(
      candidate_indices,
      MakeReshapeHlo({batch, num_chunks * k}, candidate_indices));

  HloInstruction* merge = AddTopKLike(topk, candidates, k, comparator);
  if (plan.size() > 1) {
    ABSL_ASSIGN_OR_RETURN(HloInstruction * split_merge,
                          SplitForTriton(Cast<HloCustomCallInstruction>(merge),
                                         batch, plan.subspan(1), comparator));
    ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(merge));
    merge = split_merge;
  }
  ABSL_ASSIGN_OR_RETURN(HloInstruction * values,
                        MakeGetTupleElementHlo(merge, 0));
  ABSL_ASSIGN_OR_RETURN(HloInstruction * positions,
                        MakeGetTupleElementHlo(merge, 1));
  // Index of the candidate at each position, i.e. candidate_indices[row, pos].
  const Shape start_shape = ShapeUtil::MakeShape(S32, {batch, k, 1});
  ABSL_ASSIGN_OR_RETURN(positions, MakeReshapeHlo(start_shape, positions));
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * starts,
      MakeConcatHlo({MakeIotaHlo(comp, start_shape, 0), positions}, 2));
  HloInstruction* indices = comp->AddInstruction(HloInstruction::CreateGather(
      ShapeUtil::MakeShape(S32, {batch, k}), candidate_indices, starts,
      HloGatherInstruction::MakeGatherDimNumbers(
          /*offset_dims=*/{}, /*collapsed_slice_dims=*/{0, 1},
          /*start_index_map=*/{0, 1}, /*index_vector_dim=*/2),
      /*slice_sizes=*/{1, 1}, /*indices_are_sorted=*/false));

  ABSL_ASSIGN_OR_RETURN(values,
                        MakeReshapeHlo(topk->shape().tuple_shapes(0), values));
  ABSL_ASSIGN_OR_RETURN(indices,
                        MakeReshapeHlo(topk->shape().tuple_shapes(1), indices));
  return comp->AddInstruction(HloInstruction::CreateTuple({values, indices}));
}

class TopkSplitterVisitor : public DfsHloRewriteVisitor {
 public:
  TopkSplitterVisitor(size_t split_threshold,
                      const std::optional<se::DeviceDescription>& device_info)
      : split_threshold_(split_threshold), device_info_(device_info) {}

  absl::Status HandleCustomCall(HloInstruction* inst) override {
    HloCustomCallInstruction* topk = DynCast<HloCustomCallInstruction>(inst);
    if (topk == nullptr || topk->custom_call_target() != "TopK") {
      return absl::OkStatus();
    }
    const TritonTopKConfig* config = GetTritonTopKConfig(device_info_);
    if (config != nullptr &&
        (!HasValidStaticTopKShapes(*topk) || !topk->has_to_apply())) {
      return absl::OkStatus();
    }
    if (config != nullptr &&
        IsTritonTopKEnabled(device_info_->gpu_compute_capability(),
                            topk->GetModule())) {
      const Shape& data_shape = topk->operand(0)->shape();
      if (data_shape.dimensions().back() > kMaxS32Extent) {
        return absl::OkStatus();
      }
      // The gather uses an S32 row iota. Check before flattening the batch.
      int64_t batch = 1;
      const auto dims = data_shape.dimensions();
      for (int64_t dim : dims.first(dims.size() - 1)) {
        if (dim == 0 || batch > kMaxS32Extent / dim) {
          return absl::OkStatus();
        }
        batch *= dim;
      }
      const auto plan = PlanTritonSplit(*topk, batch, *device_info_, *config);
      if (!plan.empty()) {
        // Splitting uses both outputs even for a value-only TopK. The fallback
        // sort therefore needs a four-parameter comparator.
        ABSL_ASSIGN_OR_RETURN(HloComputation * comparator,
                              GetOrCreateFourParamComparator(
                                  topk->to_apply(), topk->GetModule()));
        ABSL_ASSIGN_OR_RETURN(HloInstruction * split,
                              SplitForTriton(topk, batch, plan, comparator));
        return ReplaceInstruction(topk, split);
      }
      // The legacy splitter only accepts one row. Higher ranks need the
      // ordinary fallback if the Triton split was declined.
      if (data_shape.dimensions().size() > 2) {
        return absl::OkStatus();
      }
    }
    HloComputation* comp = inst->parent();
    Shape data_shape = topk->operand(0)->shape();
    bool has_batch = data_shape.dimensions().size() == 2;
    // TODO(doak): Support multiple batches.
    if (has_batch && data_shape.dimensions(0) != 1) {
      return absl::OkStatus();
    }
    size_t n = data_shape.dimensions(has_batch ? 1 : 0);
    int64_t k = topk->shape().tuple_shapes(0).dimensions(has_batch ? 1 : 0);
    // If K approaches N, splitting the input will not be beneficial anymore.
    if (k > sqrt(n)) {
      return absl::OkStatus();
    }
    // TODO(doak): Relax this alignment requirement.
    if (n % kRequiredAlignment != 0) {
      return absl::OkStatus();
    }
    if (n <= split_threshold_) {
      return absl::OkStatus();
    }
    TF_RET_CHECK(topk->called_computations().size() == 1)
        << "Expected TopK custom call to have 1 called computation, got "
        << topk->called_computations().size();
    ABSL_ASSIGN_OR_RETURN(
        HloComputation * sort_comparator,
        GetOrCreateFourParamComparator(topk->to_apply(), comp->parent()));
    int new_batch =
        std::min(absl::bit_floor(n / split_threshold_), kMaximumBatchSize);
    int new_n = n / new_batch;
    // Split the input into B batches and compute TopK over the batched arrays.
    Shape split_input_shape =
        ShapeUtil::MakeShape(data_shape.element_type(), {new_batch, new_n});
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * reshaped,
        MakeReshapeHlo(split_input_shape, topk->mutable_operand(0)));
    Shape batch_topk_shape = ShapeUtil::MakeTupleShape(
        {ShapeUtil::MakeShape(data_shape.element_type(), {new_batch, k}),
         ShapeUtil::MakeShape(S32, {new_batch, k})});
    HloInstruction* batch_topk =
        comp->AddInstruction(HloInstruction::CreateCustomCall(
            batch_topk_shape, {reshaped}, sort_comparator, "TopK",
            topk->raw_backend_config_string()));
    // Fix indices, adding j*split_N to the j-th batch of indices.
    ABSL_ASSIGN_OR_RETURN(HloInstruction * indices,
                          MakeGetTupleElementHlo(batch_topk, 1));
    ABSL_ASSIGN_OR_RETURN(HloInstruction * values,
                          MakeGetTupleElementHlo(batch_topk, 0));
    Shape iota_shape = ShapeUtil::MakeShape(S32, {new_batch});
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * fix,
        MakeBinaryHlo(
            HloOpcode::kMultiply, MakeIotaHlo(comp, iota_shape, 0),
            MakeBroadcastHlo(MakeR0ConstantHlo<int32_t>(comp, new_n),
                             /*broadcast_dimensions=*/{}, iota_shape)));
    ABSL_ASSIGN_OR_RETURN(
        indices, MakeBinaryHlo(HloOpcode::kAdd, indices,
                               MakeBroadcastHlo(fix, {0}, indices->shape())));
    // With the indices restored, compute a final top-k. Since this topk uses
    // arbitrary indices, we need to use sort+slice.
    Shape linear_index_shape = ShapeUtil::MakeShape(S32, {k * new_batch});
    Shape linear_shape = ShapeUtil::ChangeElementType(
        linear_index_shape, data_shape.element_type());
    Shape linear_sort_shape =
        ShapeUtil::MakeTupleShape({linear_shape, linear_index_shape});
    // Assuming the outputs of the TopK above are stably sorted, using a stable
    // sort here is enough to guarantee global stable sorting:
    //  - Within a blocks elements are stably sorted by TopK.
    //  - Since blocks are organized linearly from smallest to largest, the
    //    index used on the stable sort below will also respect block ordering.
    HloInstruction* aggregated_sort =
        comp->AddInstruction(HloInstruction::CreateSort(
            linear_sort_shape, 0,
            {*MakeReshapeHlo(linear_shape, values),
             *MakeReshapeHlo(linear_index_shape, indices)},
            sort_comparator, /*is_stable=*/true));
    auto slice_tuple = [&](HloInstruction* sort, const size_t index) {
      return *MakeReshapeHlo(
          topk->shape().tuple_shapes(index),
          *MakeSliceHlo(*MakeGetTupleElementHlo(sort, index), {0}, {k}, {1}));
    };
    return ReplaceInstruction(topk,
                              comp->AddInstruction(HloInstruction::CreateTuple({
                                  slice_tuple(aggregated_sort, 0),
                                  slice_tuple(aggregated_sort, 1),
                              })));
  }

 private:
  // Expands a 2-parameter value-only comparator into a 4-parameter comparator
  // by appending two unused S32 scalar index parameters so it matches the arity
  // required by two-operand (value, index) sort and TopK instructions.
  absl::StatusOr<HloComputation*> GetOrCreateFourParamComparator(
      HloComputation* comparator, HloModule* module) {
    if (comparator->num_parameters() == 4) {
      return comparator;
    }
    TF_RET_CHECK(comparator->num_parameters() == 2)
        << "Expected TopK comparator to have 2 or 4 parameters, got "
        << comparator->num_parameters();
    HloComputation*& expanded = expanded_comparators_[comparator];
    if (expanded != nullptr) {
      return expanded;
    }
    Shape scalar_s32 = ShapeUtil::MakeScalarShape(S32);
    std::unique_ptr<HloInstruction> lhs_idx =
        HloInstruction::CreateParameter(2, scalar_s32, "p.1.lhs");
    std::unique_ptr<HloInstruction> rhs_idx =
        HloInstruction::CreateParameter(3, scalar_s32, "p.1.rhs");
    std::vector<const HloInstruction*> extra_parameters = {lhs_idx.get(),
                                                           rhs_idx.get()};
    expanded = module->AddEmbeddedComputation(comparator->CloneWithReplacements(
        /*replacements=*/nullptr, extra_parameters));
    return expanded;
  }

  size_t split_threshold_;
  const std::optional<se::DeviceDescription>& device_info_;
  absl::flat_hash_map<const HloComputation*, HloComputation*>
      expanded_comparators_;
};

}  // namespace

absl::StatusOr<bool> TopKSplitter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return TopkSplitterVisitor(split_threshold_, device_info_)
      .RunOnModule(module, execution_threads);
}

}  // namespace gpu
}  // namespace xla
