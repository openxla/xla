/* Copyright 2017 The OpenXLA Authors.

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

#ifndef XLA_SERVICE_HLO_COST_ANALYSIS_H_
#define XLA_SERVICE_HLO_COST_ANALYSIS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>

#include "absl/base/attributes.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/dfs_hlo_visitor.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {

// HloCostAnalysis traverses an HLO graph and calculates the amount of
// computations required for the graph. Each HLO instruction handler provides
// the computation cost of the instruction, and the values are accumulated
// during the traversal for the entire graph. We treat normal floating point
// operations separately from transcendental operations.
class HloCostAnalysis : public ConstDfsHloVisitor {
 public:
  enum class PropertyKind : uint8_t {
    kFlops = 0,
    kTranscendentals = 1,
    kBytesAccessed = 2,
    kOptimalSeconds = 3,
    kUtilization = 4,
    kOperandUtilization = 5,
    kOperandBytesAccessed = 6,
    kOutputBytesAccessed = 7,
    kReserved0 = 8,
  };

  // Structured key for indexing into Properties without formatting or parsing
  // ShapeIndex strings. ShapeIndex uses int64_t, but tuple indices fit in
  // int32_t; using int32_t keeps keys compact and improves hash table locality.
  struct PropertyKey {
    PropertyKind kind = PropertyKind::kFlops;
    std::optional<int32_t> operand_num = std::nullopt;
    absl::InlinedVector<int32_t, 4> shape_index;

    std::string ToString() const;

    template <typename H>
    friend H AbslHashValue(H h, const PropertyKey& key) {
      h = H::combine(std::move(h), key.kind, key.operand_num,
                     key.shape_index.size());
      for (int32_t idx : key.shape_index) {
        h = H::combine(std::move(h), idx);
      }
      return h;
    }

    friend bool operator==(const PropertyKey& lhs, const PropertyKey& rhs) {
      return lhs.kind == rhs.kind && lhs.operand_num == rhs.operand_num &&
             lhs.shape_index == rhs.shape_index;
    }

    friend bool operator!=(const PropertyKey& lhs, const PropertyKey& rhs) {
      return !(lhs == rhs);
    }

    friend std::ostream& operator<<(std::ostream& os, const PropertyKey& key) {
      return os << key.ToString();
    }
  };

  static inline constexpr absl::string_view kFlopsKey = "flops";
  static inline constexpr absl::string_view kTranscendentalsKey =
      "transcendentals";
  static inline constexpr absl::string_view kBytesAccessedKey =
      "bytes accessed";
  static inline constexpr absl::string_view kOptimalSecondsKey =
      "optimal_seconds";
  static inline constexpr absl::string_view kUtilizationKey = "utilization";

  // Key reserved for use by subclasses.  This gets the same special "fast
  // path" treatment in Properties as the other keys above.
  static inline constexpr absl::string_view kReserved0Key = "reserved0";

  // A data structure like hash_map<string, float> for storing info about an HLO
  // instruction or computation.
  //
  // Note that unlike a regular hashtable, there's no notion of an "unset" key.
  // All keys are logically present, with value 0.
  //
  // This data structure *could* be simply map<string, float>, and indeed it
  // was, once.  The problem is, XLA:GPU uses HloCostAnalysis during
  // compilation.  This class is used *everywhere* within cost analysis, and the
  // hashtable lookups added up to the majority (!) of its runtime.
  //
  // This is a bit silly, because the vast majority of the time, we're looking
  // up a small, fixed set of keys.  So you might be tempted to convert
  // Properties into a simple struct of floats.
  //
  // The problem with *that* is threefold.  (1) subclasses expect to be able to
  // store arbitrary keys inside Properties.  This doesn't work if it's a
  // struct.  (2) We expect to be able to store *and retrieve* values
  // representing e.g. "the utilization of operand n at shape index i", and (3)
  // the hashtable-ness of this class is part of XLA's public API and so is hard
  // to change.
  //
  // So instead we end up with this Frankenstein's monster of a class.  It
  // *acts* like a hashtable, but before falling back to the hashtable, it
  // checks whether the string matches one of a list of "known keys".  If so, it
  // returns that special value from the struct.
  //
  // Normally this would be much worse than just using a plain hashtable.  But
  // we happen to know that you're almost always doing prop[kKnownKey], in which
  // case operator[] can be inlined and the string comparison optimized away.
  //
  // Sorry for all this complexity, but this is the most impactful single
  // optimization we were able make to GPU compilation time.
  //
  class Properties {
   public:
    Properties() noexcept : inline_props_{}, flags_(0) {}
    ~Properties() = default;

    Properties(const Properties& other)
        : inline_props_(other.inline_props_), flags_(other.flags_) {
      if (other.extra_props_ != nullptr) {
        CopyExtraPropsFrom(other);
      }
    }

    Properties& operator=(const Properties& other) {
      if (this != &other) {
        inline_props_ = other.inline_props_;
        flags_ = other.flags_;
        if (other.extra_props_ != nullptr) {
          CopyExtraPropsFrom(other);
        } else {
          extra_props_.reset();
        }
      }
      return *this;
    }

    Properties(Properties&& other) noexcept
        : inline_props_(other.inline_props_),
          flags_(std::exchange(other.flags_, 0)),
          extra_props_(std::move(other.extra_props_)) {}

    Properties& operator=(Properties&& other) noexcept {
      if (this != &other) {
        inline_props_ = other.inline_props_;
        flags_ = std::exchange(other.flags_, 0);
        extra_props_ = std::move(other.extra_props_);
      }
      return *this;
    }

    ABSL_ATTRIBUTE_ALWAYS_INLINE float& operator[](absl::string_view property) {
      if (int i = FindInlinePropIndex(property); i >= 0) {
        return inline_props_[i];
      }
      return GetPropertyFallbackSlow(property);
    }

    ABSL_ATTRIBUTE_ALWAYS_INLINE float operator[](
        absl::string_view property) const {
      if (int i = FindInlinePropIndex(property); i >= 0) {
        return inline_props_[i];
      }
      return extra_props_ != nullptr ? GetPropertyFallbackSlow(property) : 0.0f;
    }

    float& operator[](const PropertyKey& key);
    float operator[](const PropertyKey& key) const;

    template <typename Fn>
    void ForEach(Fn&& fn) const {
      ForEachInline(fn, std::make_index_sequence<kNumInlineProps>{});
      if (extra_props_ != nullptr) {
        ForEachExtraProp(fn);
      }
    }

    // No getters/setters for simple properties like flops().  For these,
    // props[kFlopsKey] gets optimized to `return inline_props_[kInlineFlops]`
    // just fine.

    // Getters/setters for more complex properties like operand utilization,
    // where we have a fastpath, e.g., operand 0/1 + shape_index {}.
    float operand_utilization(int64_t operand,
                              const ShapeIndex& shape_index = {}) const {
      if (shape_index.empty()) {
        if (operand == 0) {
          return inline_props_[kInlineOperand0Utilization];
        }
        if (operand == 1) {
          return inline_props_[kInlineOperand1Utilization];
        }
        if ((flags_ & kHasExtraRootOperandUtilization) == 0) {
          return 0.0f;
        }
      } else if ((flags_ & kHasNonRootOperandUtilization) == 0) {
        return 0.0f;
      }
      return LookupIndexedProperty(PropertyKind::kOperandUtilization, operand,
                                   shape_index);
    }
    void set_operand_utilization(int64_t operand, float value) {
      set_operand_utilization(operand, /*shape_index=*/{}, value);
    }
    void set_operand_utilization(int64_t operand, const ShapeIndex& shape_index,
                                 float value) {
      if (shape_index.empty()) {
        if (operand == 0) {
          inline_props_[kInlineOperand0Utilization] = value;
          return;
        }
        if (operand == 1) {
          inline_props_[kInlineOperand1Utilization] = value;
          return;
        }
      }
      SetIndexedProperty(PropertyKind::kOperandUtilization, operand,
                         shape_index, value);
    }

    float operand_bytes_accessed(int64_t operand,
                                 const ShapeIndex& shape_index = {}) const {
      if (shape_index.empty()) {
        if (operand == 0) {
          return inline_props_[kInlineOperand0BytesAccessed];
        }
        if (operand == 1) {
          return inline_props_[kInlineOperand1BytesAccessed];
        }
        if ((flags_ & kHasExtraRootOperandBytesAccessed) == 0) {
          return 0.0f;
        }
      } else if ((flags_ & kHasNonRootOperandBytesAccessed) == 0) {
        return 0.0f;
      }
      return LookupIndexedProperty(PropertyKind::kOperandBytesAccessed, operand,
                                   shape_index);
    }
    void set_operand_bytes_accessed(int64_t operand, float value) {
      set_operand_bytes_accessed(operand, /*shape_index=*/{}, value);
    }
    void set_operand_bytes_accessed(int64_t operand,
                                    const ShapeIndex& shape_index,
                                    float value) {
      if (shape_index.empty()) {
        if (operand == 0) {
          inline_props_[kInlineOperand0BytesAccessed] = value;
          return;
        }
        if (operand == 1) {
          inline_props_[kInlineOperand1BytesAccessed] = value;
          return;
        }
      }
      SetIndexedProperty(PropertyKind::kOperandBytesAccessed, operand,
                         shape_index, value);
    }

    float output_bytes_accessed(const ShapeIndex& shape_index = {}) const {
      if (shape_index.empty()) {
        return inline_props_[kInlineOutputRootBytesAccessed];
      }
      if ((flags_ & kHasNonRootOutputBytesAccessed) == 0) {
        return 0.0f;
      }
      return LookupIndexedProperty(PropertyKind::kOutputBytesAccessed,
                                   std::nullopt, shape_index);
    }
    void set_output_bytes_accessed(float value) {
      set_output_bytes_accessed({}, value);
    }
    void set_output_bytes_accessed(const ShapeIndex& shape_index, float value) {
      if (shape_index.empty()) {
        inline_props_[kInlineOutputRootBytesAccessed] = value;
        return;
      }
      SetIndexedProperty(PropertyKind::kOutputBytesAccessed, std::nullopt,
                         shape_index, value);
    }

    std::string ToString(bool print_named_properties = false) const;

   private:
    friend class HloCostAnalysis;

    enum InlineProp : uint8_t {
      kInlineFlops = 0,
      kInlineTranscendentals,
      kInlineBytesAccessed,
      kInlineOptimalSeconds,
      kInlineUtilization,
      kInlineOperand0Utilization,
      kInlineOperand1Utilization,
      kInlineOperand0BytesAccessed,
      kInlineOperand1BytesAccessed,
      kInlineOutputRootBytesAccessed,
      // Field reserved for use by subclasses.
      kInlineReserved0,
      kNumInlineProps,
    };

    // These must match GetOperandUtilizationKey(0, {}).ToString() etc.
    static constexpr std::array<absl::string_view, kNumInlineProps>
        kInlinePropKeys = {
            kFlopsKey,           kTranscendentalsKey,
            kBytesAccessedKey,   kOptimalSecondsKey,
            kUtilizationKey,     "utilization0{}",
            "utilization1{}",    "bytes accessed0{}",
            "bytes accessed1{}", "bytes accessedout{}",
            kReserved0Key,
    };

    // Always-inlined and loop-free so compilers constant-fold prop[kKnownKey]
    // (and non-matching string literals) before SROA, avoiding string
    // comparisons and redundant stack reloads on the hot path.
    template <size_t... Is>
    ABSL_ATTRIBUTE_ALWAYS_INLINE static constexpr int FindInlinePropIndexImpl(
        absl::string_view p, std::index_sequence<Is...>) {
      int idx = -1;
      (
          [&] {
            if (idx < 0 && p == kInlinePropKeys[Is]) {
              idx = static_cast<int>(Is);
            }
          }(),
          ...);
      return idx;
    }

    ABSL_ATTRIBUTE_ALWAYS_INLINE static constexpr int FindInlinePropIndex(
        absl::string_view p) {
      return FindInlinePropIndexImpl(
          p, std::make_index_sequence<kNumInlineProps>{});
    }

    template <typename Fn, size_t... Is>
    ABSL_ATTRIBUTE_ALWAYS_INLINE void ForEachInline(
        Fn&& fn, std::index_sequence<Is...>) const {
      (
          [&] {
            if (inline_props_[Is] != 0) {
              fn(kInlinePropKeys[Is], inline_props_[Is]);
            }
          }(),
          ...);
    }

    // Bitmask flags indicating which categories of non-inline indexed
    // properties may be present in extra_props_. Used to return 0.0f on misses
    // without chasing extra_props_ or hashing keys.
    static constexpr uint8_t kHasExtraRootOperandUtilization = 1 << 0;
    static constexpr uint8_t kHasNonRootOperandUtilization = 1 << 1;
    static constexpr uint8_t kHasExtraRootOperandBytesAccessed = 1 << 2;
    static constexpr uint8_t kHasNonRootOperandBytesAccessed = 1 << 3;
    static constexpr uint8_t kHasNonRootOutputBytesAccessed = 1 << 4;

    struct ExtraProperties;
    struct ExtraPropertiesDeleter {
      void operator()(ExtraProperties* p) const;
    };

    // Slow fallback for string-keyed lookups that do not match an inline key.
    // Must parse structured operand/output keys or look up custom strings in
    // extra_props_. Callers accessing operand/output properties should prefer
    // the typed accessors or operator[](const PropertyKey&).
    float& GetPropertyFallbackSlow(absl::string_view property);
    float GetPropertyFallbackSlow(absl::string_view property) const;

    float LookupIndexedProperty(PropertyKind kind,
                                std::optional<int64_t> operand,
                                ShapeIndexView shape_index) const;
    void SetIndexedProperty(PropertyKind kind, std::optional<int64_t> operand,
                            ShapeIndexView shape_index, float value);
    void ForEachExtraProp(
        absl::FunctionRef<void(absl::string_view, float)> fn) const;

    static std::optional<size_t> GetInlinePropIndex(const PropertyKey& key);
    ExtraProperties& EnsureExtraProps();
    void CopyExtraPropsFrom(const Properties& other);
    void UpdateFlagsForKey(const PropertyKey& key);

    // Internal bulk operations used by HloCostAnalysis to avoid formatting and
    // re-parsing structured keys during traversal and aggregation.
    void Add(const Properties& other);
    void Subtract(const Properties& other);
    void TakeMax(const Properties& other);
    float ComputeBottleneckTime(const Properties& per_second_rates,
                                const Properties& min_latencies_seconds) const;

    std::array<float, kNumInlineProps> inline_props_;
    uint8_t flags_;
    std::unique_ptr<ExtraProperties, ExtraPropertiesDeleter> extra_props_;
  };

  // shape_size is a function which returns the size in bytes of the top-level
  // buffer of a shape.
  using ShapeSizeFunction = std::function<int64_t(const Shape&)>;

  static constexpr int64_t kDefaultPointerSize = 8;
  static int64_t DefaultShapeSize(const Shape& shape);

  // A struct to encapsulate hardware-related options. This includes the shape
  // size function, which is used to encode hardware-specific padding and per
  // second rates of FLOPs, bytes per second (available bandwidth), and
  // transcendentals per second.
  struct Options {
    // Function which computes the size of the top-level of a given shape (not
    // including nested elements, if any). If null then bytes_accessed methods
    // return an error.
    ShapeSizeFunction shape_size = DefaultShapeSize;
    // How much of each property can be processed per second. E.g. if the
    // property is bytes accessed, this is the number of bytes that can be
    // processed per second. Is empty if no rates have been set.
    Properties per_second_rates = {};
    // The minimum amount of time (in seconds) required to process per each
    // property. Hardware design choices (e.g., clock speeds, memory access
    // latencies) impose a lower bound on the duration of any operation, even
    // the simplest ones.
    Properties min_latencies_seconds;
    // Operations like broadcast with reused inputs are not handled
    // efficiently on some platforms. Depending on the goal of the analysis
    // we may need to count or ignore them.
    bool count_multiple_input_accesses = false;

    // Set the rates used to calculate the time taken by the computation.
    void set_flops_per_second(float value) {
      per_second_rates[kFlopsKey] = value;
    }
    void set_flops_min_latency_second(float value) {
      min_latencies_seconds[kFlopsKey] = value;
    }
    void set_transcendentals_per_second(float value) {
      per_second_rates[kTranscendentalsKey] = value;
    }
    void set_bytes_per_second(float value) {
      per_second_rates[kBytesAccessedKey] = value;
    }
    void set_bytes_min_latency_second(float value) {
      min_latencies_seconds[kBytesAccessedKey] = value;
    }

    // Returns the specified per-second rate used by cost analysis.
    float per_second_rate(absl::string_view key) const {
      return per_second_rates[key];
    }

    float min_latency_seconds(absl::string_view key) const {
      return min_latencies_seconds[key];
    }

    std::string ToString() const {
      return absl::StrFormat(
          "HloCostAnalysis::Options{\n"
          " per_second_rates: %s\n"
          " min_latency_seconds: %s\n"
          " count_multiple_input_accesses: %d\n"
          "}",
          per_second_rates.ToString(), min_latencies_seconds.ToString(),
          count_multiple_input_accesses);
    }
  };

  explicit HloCostAnalysis(const Options& options);
  explicit HloCostAnalysis(ShapeSizeFunction shape_size = DefaultShapeSize,
                           const Properties& per_second_rates = {},
                           const Properties& min_latency_seconds = {});

  // For all element-wise instruction we call HandleElementwiseOp. If necessary,
  // override HandleElementwiseOp instead.
  absl::Status HandleElementwiseUnary(const HloInstruction* hlo) final;
  absl::Status HandleElementwiseBinary(const HloInstruction* hlo) final;
  absl::Status HandleSelect(const HloInstruction* hlo) final;
  absl::Status HandleCompare(const HloInstruction* compare) final;
  absl::Status HandleClamp(const HloInstruction* clamp) final;
  absl::Status HandleFma(const HloInstruction* fma) final;
  absl::Status HandleConvert(const HloInstruction* convert) final;

  // Utility function to handle all element-wise operations.
  virtual absl::Status HandleElementwiseOp(
      const HloInstruction* hlo_instruction);

  absl::Status HandleConstant(const HloInstruction* constant) override;
  absl::Status HandleIota(const HloInstruction* iota) override;
  absl::Status HandleGetTupleElement(
      const HloInstruction* get_tuple_element) override;
  absl::Status HandleReducePrecision(const HloInstruction* hlo) override;
  absl::Status HandleConcatenate(const HloInstruction* concatenate) override;
  absl::Status HandleAsyncStart(const HloInstruction* async_start) override;
  absl::Status HandleAsyncUpdate(const HloInstruction* async_update) override;
  absl::Status HandleAsyncDone(const HloInstruction* async_done) override;
  absl::Status HandleCopyStart(const HloInstruction* send) override;
  absl::Status HandleCopyDone(const HloInstruction* send_done) override;
  absl::Status HandleSend(const HloInstruction* send) override;
  absl::Status HandleSendDone(const HloInstruction* send_done) override;
  absl::Status HandleRecv(const HloInstruction* recv) override;
  absl::Status HandleRecvDone(const HloInstruction* recv_done) override;
  absl::Status HandleCopy(const HloInstruction* copy) override;
  absl::Status HandleDot(const HloInstruction* dot) override;
  absl::Status HandleRaggedDot(const HloInstruction* dot) override;
  absl::Status HandleScaledDot(const HloInstruction* dot) override;
  absl::Status HandleDotGeneral(const HloInstruction* dot) override;
  absl::Status HandleConvolution(const HloInstruction* convolution) override;
  absl::Status HandleFft(const HloInstruction* fft) override;
  absl::Status HandleTriangularSolve(const HloInstruction* hlo) override;
  absl::Status HandleCholesky(const HloInstruction* hlo) override;
  absl::Status HandleOptimizationBarrier(const HloInstruction* hlo) override;
  absl::Status HandleAllGather(const HloInstruction* hlo) override;
  absl::Status HandleAllGatherStart(const HloInstruction* hlo) override;
  absl::Status HandleAllGatherDone(const HloInstruction* hlo) override;
  absl::Status HandleAllReduce(const HloInstruction* crs) override;
  absl::Status HandleReduceScatter(const HloInstruction* hlo) override;
  absl::Status HandleAllReduceStart(const HloInstruction* hlo) override;
  absl::Status HandleAllReduceDone(const HloInstruction* hlo) override;
  absl::Status HandleAllToAll(const HloInstruction* hlo) override;
  absl::Status HandleRaggedAllToAll(const HloInstruction* hlo) override;
  absl::Status HandleCollectiveBroadcast(const HloInstruction* hlo) override;
  absl::Status HandleCollectiveReduce(const HloInstruction* hlo) override;
  absl::Status HandleCollectivePermute(const HloInstruction* hlo) override;
  absl::Status HandleCollectivePermuteStart(const HloInstruction* hlo) override;
  absl::Status HandleCollectivePermuteDone(const HloInstruction* hlo) override;
  absl::Status HandleReplicaId(const HloInstruction* hlo) override;
  absl::Status HandlePartitionId(const HloInstruction* hlo) override;
  absl::Status HandleInfeed(const HloInstruction* infeed) override;
  absl::Status HandleOutfeed(const HloInstruction* outfeed) override;
  absl::Status HandleRng(const HloInstruction* random) override;
  absl::Status HandleRngBitGenerator(const HloInstruction* random) override;
  absl::Status HandleRngGetAndUpdateState(
      const HloInstruction* random) override;
  absl::Status HandleReverse(const HloInstruction* reverse) override;
  absl::Status HandleShuffle(const HloInstruction* shuffle) override;
  absl::Status HandleSort(const HloInstruction* sort) override;
  absl::Status HandleParameter(const HloInstruction* parameter) override;
  absl::Status HandleReduce(const HloInstruction* reduce) override;
  absl::Status HandleScan(const HloInstruction* scan) override;
  absl::Status HandleBatchNormTraining(
      const HloInstruction* batch_norm_training) override;
  absl::Status HandleBatchNormInference(
      const HloInstruction* batch_norm_inference) override;
  absl::Status HandleBatchNormGrad(
      const HloInstruction* batch_norm_grad) override;
  absl::Status HandleFusion(const HloInstruction* fusion) override;
  absl::Status HandleCall(const HloInstruction* call) override;
  absl::Status HandleCustomCall(const HloInstruction* custom_call) override;
  absl::Status HandleSlice(const HloInstruction* slice) override;
  absl::Status HandleDynamicSlice(const HloInstruction* dynamic_slice) override;
  absl::Status HandleDynamicUpdateSlice(
      const HloInstruction* dynamic_update_slice) override;
  absl::Status HandleTuple(const HloInstruction* tuple) override;
  absl::Status HandleMap(const HloInstruction* map) override;
  absl::Status HandleReduceWindow(const HloInstruction* reduce_window) override;
  absl::Status HandleSelectAndScatter(
      const HloInstruction* instruction) override;
  absl::Status HandleBitcast(const HloInstruction* bitcast) override;
  absl::Status HandleBroadcast(const HloInstruction* broadcast) override;
  absl::Status HandlePad(const HloInstruction* pad) override;
  absl::Status HandleReshape(const HloInstruction* reshape) override;
  absl::Status HandleDynamicReshape(const HloInstruction* reshape) override;
  absl::Status HandleAddDependency(
      const HloInstruction* add_dependency) override;
  absl::Status HandleAfterAll(const HloInstruction* token) override;
  absl::Status HandleTranspose(const HloInstruction* transpose) override;
  absl::Status HandleWhile(const HloInstruction* xla_while) override;
  absl::Status HandleConditional(const HloInstruction* conditional) override;
  absl::Status HandleGather(const HloInstruction* gather) override;
  absl::Status HandleScatter(const HloInstruction* hlo) override;
  absl::Status HandleGetDimensionSize(const HloInstruction* get_size) override;
  absl::Status HandleSetDimensionSize(const HloInstruction* set_size) override;
  absl::Status HandleTopK(const HloInstruction* topk) override;
  absl::Status FinishVisit(const HloInstruction* root) override;

  absl::Status Preprocess(const HloInstruction* hlo) override;
  absl::Status Postprocess(const HloInstruction* hlo) override;

  // Enable efficient updates if a known small set of instructions within an
  // HLO graph was modified.
  // Updates the cost analysis by removing one instruction.
  virtual absl::Status RemoveInstruction(const HloInstruction* instruction);
  // Updates the cost analysis by re-doing the analysis of one instruction.
  absl::Status RevisitInstruction(const HloInstruction* instruction);

  // Decorates shape_size_ by returning 0 immediately if the shape does not have
  // a layout.
  int64_t GetShapeSize(const Shape& shape) const;

  // Returns properties for the computation.
  float flop_count() const;
  float transcendental_count() const;
  float bytes_accessed() const;
  float optimal_seconds() const;

  Properties properties(const HloInstruction& hlo) const;
  // Returns the respective cost computed for a particular HLO instruction, or 0
  // if the HLO was not found to have a cost in the analysis.
  //
  // Note that the cost for sub HLO instructions are also returned if asked. For
  // example, body and condition of a while, fused instructions within a
  // fusion, or the add instruction of a reduce.
  int64_t flop_count(const HloInstruction& hlo) const;
  int64_t transcendental_count(const HloInstruction& hlo) const;
  int64_t bytes_accessed(const HloInstruction& hlo) const;
  int64_t operand_bytes_accessed(const HloInstruction& hlo, int64_t operand_num,
                                 const ShapeIndex& index = {}) const;
  // Value indicating how much each input of the instruction
  // is used assuming its output is fully used.
  // This is 1.0 for most cases except operations involving slicing (<1)
  // and on some backends in addition reuse of inputs (>1).
  float operand_utilization(const HloInstruction& hlo, int64_t operand_num,
                            const ShapeIndex& index = {}) const;
  int64_t output_bytes_accessed(const HloInstruction& hlo,
                                const ShapeIndex& index = {}) const;
  float optimal_seconds(const HloInstruction& hlo) const;

  // Get bytes read/written by this HLO. If memory_space is provided, it returns
  // the bytes read/written from/to the given memory space only.
  int64_t GetBytesRead(
      const HloInstruction& hlo,
      std::optional<int64_t> memory_space = std::nullopt) const;
  int64_t GetBytesWritten(
      const HloInstruction& hlo,
      std::optional<int64_t> memory_space = std::nullopt) const;

  const Properties& properties() const { return properties_sum_; }
  float property(absl::string_view key) { return properties_sum_[key]; }

  // Returns the specified per-second rate used by cost analysis.
  float per_second_rate(absl::string_view key) const {
    return options_.per_second_rate(key);
  }
  // Returns the specified minimum latency used by cost analysis.
  float min_latency_seconds(absl::string_view key) const {
    return options_.min_latency_seconds(key);
  }

  // Return the key that is used to index into Properties for the specified
  // input/output at the shape index.
  static PropertyKey GetOperandBytesAccessedKey(int64_t operand_num,
                                                const ShapeIndex& index = {});
  static PropertyKey GetOperandUtilizationKey(int64_t operand_num,
                                              const ShapeIndex& index = {});
  static PropertyKey GetOutputBytesAccessedKey(const ShapeIndex& index = {});

  // Returns the estimated convolution flops.
  virtual int64_t GetConvolutionFlops(const HloInstruction* convolution);
  // Same as above but with parameters for shapes to allow for backends to
  // refine these.
  static int64_t GetConvolutionFlops(const HloInstruction* convolutions,
                                     const Shape& lhs_shape,
                                     const Shape& rhs_shape,
                                     const Shape& result_shape);

  // Returns the estimated dot flops.
  static int64_t GetDotFlops(const Shape& lhs_shape, const Shape& result_shape,
                             const DotDimensionNumbers& dnums);

 protected:
  // Computes the bytes accessed based on the outputs produced by the fusion
  // instruction.
  virtual absl::Status FusionProcessOutputBytesAccessed(
      const HloInstruction* fusion);

  // Computes the bytes accessed (read) based on the inputs consumed by the
  // fusion instruction.
  virtual absl::Status FusionProcessOperandBytesRead(
      const HloInstruction* fusion);

  // Computes memory access to all larger constants in the fusion instruction.
  virtual absl::Status FusionCountConstantsMemoryAccess(
      const HloInstruction* fusion);

  // Allows exclusion of certain types of inputs from bytes accessed during
  // FusionProcessOperandBytesRead.
  virtual absl::StatusOr<bool> ShouldFilterFusionInput(
      const HloInstruction* fusion, int64_t input_index) {
    return false;
  }

  // Allows exclusion of certain instructions from FusionCalculateUtilizations.
  virtual absl::StatusOr<bool> ShouldFilterFusionInstruction(
      const HloInstruction* fusion, const HloInstruction* instruction) {
    return false;
  }

  // Allows exclusion of certain types of output from bytes written during
  // FusionProcessOutputBytesAccessed.
  virtual absl::StatusOr<bool> ShouldFilterFusionOutputIndex(
      const HloInstruction* fusion, const ShapeIndex& output_index) {
    return false;
  }

  typedef absl::flat_hash_map<const HloInstruction*, Properties>
      HloToProperties;

  // An FMA counts as two floating point operations in these analyzes.
  static constexpr int64_t kFmaFlops = 2;

  // Small constants can be embedded in the assembly and not require
  // memory access.
  virtual size_t immediate_constant_max_elements() const { return 1; }

  // Creates a nested instance of HloCostAnalysis using the same Options for
  // subcomputations that cannot be evaluated in place on this instance (such as
  // detached computations or computations belonging to another HloModule).
  virtual std::unique_ptr<HloCostAnalysis> CreateNestedCostAnalysis();

  // Returns the properties computed from visiting `computation`. Results for
  // completed computations in `current_module_` are memoized in
  // `subcomputation_properties_`; uncached module subcomputations are evaluated
  // in place on this instance (so subclass overrides may be entered
  // reentrantly), while detached or foreign computations fall back to
  // CreateNestedCostAnalysis(). The cost of visited sub HLO instructions is
  // saved to `hlo_properties_` for per instruction queries.
  virtual absl::StatusOr<Properties> ProcessSubcomputation(
      HloComputation* computation);

  // Returns 0.0f if the hlo is not present in hlo_to_properties or if the key
  // is not present in hlo_to_properties[hlo]. Otherwise, returns the value that
  // the key maps to in the properties of the given hlo.
  static float GetPropertyForHlo(const HloInstruction& hlo,
                                 const PropertyKey& key,
                                 const HloToProperties& hlo_to_properties);
  static float GetPropertyForHlo(const HloInstruction& hlo,
                                 absl::string_view key,
                                 const HloToProperties& hlo_to_properties);

  // Traverses a fusion operand to find the actual bytes accessed by the fusion
  // node.
  virtual int64_t FusionParameterReadBytes(const HloInstruction* hlo) const;

  // Traverses a fusion counting total utilization of every instruction inside.
  // Currently implemented non-trivially only in the GPU cost analysis.
  virtual absl::Status FusionCalculateUtilizations(
      const HloInstruction* fusion);

  HloToProperties hlo_properties_;

  // If true, the time taken will be computed from the rates for each property
  // and the total time will be the maximum time, which is the time of the
  // bottleneck.
  bool current_should_compute_bottleneck_time_;

  // The properties of the currently visited instruction. A HandleFoo method
  // modify these to change the default values computed in Preprocess.
  Properties current_properties_;

  // The sum of the properties of all HLOs in the computation.
  Properties properties_sum_;

  // The hardware-specific options that contains things like the shape size
  // function and per-second rates.
  Options options_;

  absl::flat_hash_map<const HloInstruction*, int64_t>
      instruction_shape_size_cache_;

  // Determines which properties propagate from subcomputations to parents.
  virtual bool KeyToCopyFromSubcomputation(absl::string_view key) const;

  HloCostAnalysis(const HloCostAnalysis&) = delete;
  HloCostAnalysis& operator=(const HloCostAnalysis&) = delete;

 private:
  // Saves and restores outer computation traversal state so
  // ProcessSubcomputation can reuse this HloCostAnalysis instance in place.
  class ScopedTraversalState;

  // Tracks instruction coverage and per computation totals during a single
  // Accept traversal so FinishVisit caches only full computation visits.
  struct ComputationVisitTracker {
    const HloComputation* computation = nullptr;
    int64_t visited_instruction_count = 0;
    Properties properties_sum;
    bool valid = true;
  };

  void CopySubcomputationProperties(const Properties& sub_properties,
                                    int64_t scale, bool accumulate);

  // Maps completed HloComputations in current_module_ to their total aggregated
  // properties, including transitive nested subcomputations.
  absl::flat_hash_map<const HloComputation*, Properties>
      subcomputation_properties_;
  const HloModule* current_module_ = nullptr;
  ComputationVisitTracker active_computation_tracker_;
};

}  // namespace xla

#endif  // XLA_SERVICE_HLO_COST_ANALYSIS_H_
