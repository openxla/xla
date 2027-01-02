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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/base/no_destructor.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/runtime/buffer_allocations.h"
#include "xla/backends/cpu/runtime/call_thunk.h"
#include "xla/backends/cpu/runtime/conditional_thunk.h"
#include "xla/backends/cpu/runtime/thunk.h"
#include "xla/backends/cpu/runtime/thunk.pb.h"
#include "xla/backends/cpu/runtime/thunk_proto_serdes.h"
#include "xla/backends/cpu/runtime/thunk_testlib.h"
#include "xla/backends/cpu/runtime/while_thunk.h"
#include "xla/backends/cpu/runtime/ynnpack/ynn_fusion_thunk.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/runtime/resource_use.h"
#include "xla/service/buffer_allocation.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

constexpr absl::string_view kHloText = R"hlo(
HloModule ynn_serdes_test

add_fusion {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  ROOT add = f32[4] add(p0, p1)
}

mul_fusion {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  ROOT mul = f32[4] multiply(p0, p1)
}

called_comp {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  ROOT call_f = f32[4] fusion(p0, p1), kind=kCustom, calls=add_fusion
}

branch0_comp {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  ROOT b0_f = f32[4] fusion(p0, p1), kind=kCustom, calls=add_fusion
}

branch1_comp {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  ROOT b1_f = f32[4] fusion(p0, p1), kind=kCustom, calls=mul_fusion
}

while_cond_comp {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  cond_f = f32[4] fusion(p0, p1), kind=kCustom, calls=add_fusion
  ROOT cond_out = pred[] constant(false)
}

while_body_comp {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  ROOT body_f = f32[4] fusion(p0, p1), kind=kCustom, calls=mul_fusion
}

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  entry_add = f32[4] fusion(p0, p1), kind=kCustom, calls=add_fusion
  dead_f = f32[4] fusion(p0, p1), kind=kCustom, calls=add_fusion
  ROOT entry_mul = f32[4] fusion(entry_add, p1), kind=kCustom, calls=mul_fusion
}
)hlo";

struct ProbeObservation {
  HloDeserializationContext* context;
  bool index_populated;
};

std::vector<ProbeObservation>* g_probe_observations = nullptr;

class ProbeThunk final : public Thunk {
 public:
  ProbeThunk() : Thunk(Kind::kCopy, {"probe"}) {}

  tsl::AsyncValueRef<ExecuteEvent> Execute(const ExecuteParams&) final {
    return absl::UnimplementedError("probe");
  }

  BufferUses buffer_uses() const final { return {}; }
};

absl::Status EnsureProbeRegistered() {
  static const absl::NoDestructor<absl::Status> status(
      ThunkSerDesRegistry::Get().Register(
          Thunk::Kind::kCopy,
          [](const Thunk&, ThunkProto& proto) {
            proto.mutable_copy_thunk();
            return absl::OkStatus();
          },
          [](const ThunkProto&, const std::vector<BufferAllocation>&,
             HloDeserializationContext& hlo_context,
             const std::vector<std::shared_ptr<Resource>>*)
              -> absl::StatusOr<std::unique_ptr<Thunk>> {
            if (g_probe_observations != nullptr) {
              g_probe_observations->push_back(
                  {&hlo_context, hlo_context.computations_by_id.has_value()});
            }
            return std::make_unique<ProbeThunk>();
          }));
  return *status;
}

class YnnFusionThunkSerDesTest : public ::testing::Test {
 protected:
  YnnFusionThunkSerDesTest()
      : shape_(ShapeUtil::MakeShape(F32, {4})),
        lhs_(LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f})),
        rhs_(LiteralUtil::CreateR1<float>({4.0f, 3.0f, 2.0f, 1.0f})),
        out_(LiteralUtil::CreateR1<float>({0.0f, 0.0f, 0.0f, 0.0f})),
        pred_(LiteralUtil::CreateR0<bool>(false)) {
    allocations_.push_back(CreateBufferAllocation(0, lhs_));
    allocations_.push_back(CreateBufferAllocation(1, rhs_));
    allocations_.push_back(CreateBufferAllocation(2, out_));
    allocations_.push_back(CreateBufferAllocation(3, pred_));
    lhs_slice_ = CreateBufferAllocationSlice(allocations_[0]);
    rhs_slice_ = CreateBufferAllocationSlice(allocations_[1]);
    out_slice_ = CreateBufferAllocationSlice(allocations_[2]);
    pred_slice_ = CreateBufferAllocationSlice(allocations_[3]);
  }

  absl::StatusOr<std::unique_ptr<YnnFusionThunk>> MakeYnnThunk(
      const HloInstruction* hlo, bool use_threadpool = false) const {
    return YnnFusionThunk::Create(YnnFusionThunk::Options{use_threadpool},
                                  Thunk::Info{std::string(hlo->name())}, hlo,
                                  {{lhs_slice_, shape_}, {rhs_slice_, shape_}},
                                  {{out_slice_, shape_}},
                                  YnnFusionThunk::Builder{});
  }

  absl::StatusOr<ThunkSequence> MakeSingleYnnSequence(
      const HloInstruction* hlo, bool use_threadpool = false) const {
    ThunkSequence seq;
    ABSL_ASSIGN_OR_RETURN(seq.emplace_back(),
                          MakeYnnThunk(hlo, use_threadpool));
    return seq;
  }

  void ExpectMatches(const Thunk& thunk, const HloInstruction* expected_hlo,
                     bool expected_use_threadpool) const {
    ASSERT_EQ(thunk.kind(), Thunk::Kind::kYnnFusion);
    const auto& ynn = absl::down_cast<const YnnFusionThunk&>(thunk);
    EXPECT_EQ(ynn.hlo(), expected_hlo);
    EXPECT_EQ(ynn.options().use_threadpool, expected_use_threadpool);
    ASSERT_EQ(ynn.arguments().size(), 2);
    EXPECT_EQ(ynn.arguments()[0].slice, lhs_slice_);
    EXPECT_EQ(ynn.arguments()[0].shape, shape_);
    EXPECT_EQ(ynn.arguments()[1].slice, rhs_slice_);
    EXPECT_EQ(ynn.arguments()[1].shape, shape_);
    ASSERT_EQ(ynn.results().size(), 1);
    EXPECT_EQ(ynn.results()[0].slice, out_slice_);
    EXPECT_EQ(ynn.results()[0].shape, shape_);
  }

  Shape shape_;
  Literal lhs_;
  Literal rhs_;
  Literal out_;
  Literal pred_;
  std::vector<BufferAllocation> allocations_;
  BufferAllocation::Slice lhs_slice_;
  BufferAllocation::Slice rhs_slice_;
  BufferAllocation::Slice out_slice_;
  BufferAllocation::Slice pred_slice_;
};

HloInstruction* Find(const HloModule& module, absl::string_view comp_name,
                     absl::string_view instr_name) {
  HloComputation* comp = module.GetComputationWithName(comp_name);
  if (comp == nullptr) {
    return nullptr;
  }
  return comp->GetInstructionWithName(instr_name);
}

TEST_F(YnnFusionThunkSerDesTest, RoundTripMultipleAndNestedYnnFusionThunks) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> parsed,
                       ParseAndReturnUnverifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      HloModule::CreateFromProto(parsed->ToProto(), parsed->config()));

  const HloInstruction* entry_add = Find(*module, "main", "entry_add");
  const HloInstruction* entry_mul = Find(*module, "main", "entry_mul");
  const HloInstruction* call_f = Find(*module, "called_comp", "call_f");
  const HloInstruction* b0_f = Find(*module, "branch0_comp", "b0_f");
  const HloInstruction* b1_f = Find(*module, "branch1_comp", "b1_f");
  const HloInstruction* cond_f = Find(*module, "while_cond_comp", "cond_f");
  const HloInstruction* body_f = Find(*module, "while_body_comp", "body_f");

  ThunkSequence sequence;
  ASSERT_OK_AND_ASSIGN(sequence.emplace_back(),
                       MakeYnnThunk(entry_add, /*use_threadpool=*/false));
  ASSERT_OK_AND_ASSIGN(sequence.emplace_back(),
                       MakeYnnThunk(entry_mul, /*use_threadpool=*/true));

  ASSERT_OK_AND_ASSIGN(ThunkSequence call_seq, MakeSingleYnnSequence(call_f));
  ASSERT_OK_AND_ASSIGN(sequence.emplace_back(),
                       CallThunk::Create({"call"}, std::move(call_seq)));

  std::vector<ThunkSequence> branches;
  ASSERT_OK_AND_ASSIGN(branches.emplace_back(), MakeSingleYnnSequence(b0_f));
  ASSERT_OK_AND_ASSIGN(branches.emplace_back(), MakeSingleYnnSequence(b1_f));
  ASSERT_OK_AND_ASSIGN(
      sequence.emplace_back(),
      ConditionalThunk::Create({"cond"}, pred_slice_, std::move(branches)));

  ASSERT_OK_AND_ASSIGN(ThunkSequence while_cond, MakeSingleYnnSequence(cond_f));
  ASSERT_OK_AND_ASSIGN(ThunkSequence while_body, MakeSingleYnnSequence(body_f));
  ASSERT_OK_AND_ASSIGN(
      sequence.emplace_back(),
      WhileThunk::Create({"while"}, pred_slice_, std::move(while_cond),
                         std::move(while_body)));

  ThunkSequenceSerDesProtobuf serdes(module.get(), &allocations_);
  ASSERT_OK_AND_ASSIGN(ThunkSequenceProto proto, serdes.ToProto(sequence));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ThunkSequence> deserialized,
                       serdes.FromProto(proto));

  ASSERT_EQ(deserialized->size(), 5);
  ExpectMatches(*(*deserialized)[0], entry_add,
                /*expected_use_threadpool=*/false);
  ExpectMatches(*(*deserialized)[1], entry_mul,
                /*expected_use_threadpool=*/true);

  const auto& call = absl::down_cast<const CallThunk&>(*(*deserialized)[2]);
  ExpectMatches(*call.called_executor().thunk_sequence()[0], call_f, false);

  const auto& cond =
      absl::down_cast<const ConditionalThunk&>(*(*deserialized)[3]);
  ASSERT_EQ(cond.branch_executors().size(), 2);
  ExpectMatches(*cond.branch_executors()[0].thunk_sequence()[0], b0_f, false);
  ExpectMatches(*cond.branch_executors()[1].thunk_sequence()[0], b1_f, false);

  const auto& while_thunk =
      absl::down_cast<const WhileThunk&>(*(*deserialized)[4]);
  ExpectMatches(*while_thunk.cond_executor().thunk_sequence()[0], cond_f,
                false);
  ExpectMatches(*while_thunk.body_executor().thunk_sequence()[0], body_f,
                false);

  // Execute deserialized entry (add) and nested non-entry (mul) thunks.
  BufferAllocations buffers = CreateBufferAllocations(lhs_, rhs_, out_, pred_);
  Thunk::ExecuteParams params;
  params.buffer_allocations = &buffers;

  tsl::AsyncValueRef<Thunk::ExecuteEvent> add_event =
      (*deserialized)[0]->Execute(params);
  tsl::BlockUntilReady(add_event);
  ASSERT_FALSE(add_event.IsError()) << add_event.GetError();
  EXPECT_EQ(out_, LiteralUtil::CreateR1<float>({5.0f, 5.0f, 5.0f, 5.0f}));

  tsl::AsyncValueRef<Thunk::ExecuteEvent> mul_event =
      while_thunk.body_executor().thunk_sequence()[0]->Execute(params);
  tsl::BlockUntilReady(mul_event);
  ASSERT_FALSE(mul_event.IsError()) << mul_event.GetError();
  EXPECT_EQ(out_, LiteralUtil::CreateR1<float>({4.0f, 6.0f, 6.0f, 4.0f}));
}

TEST_F(YnnFusionThunkSerDesTest, IndexIsLazyReusedAndSharedAcrossNesting) {
  ASSERT_OK(EnsureProbeRegistered());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloText));
  const HloInstruction* entry_add = Find(*module, "main", "entry_add");
  const HloInstruction* call_f = Find(*module, "called_comp", "call_f");

  ThunkSequence sequence;
  sequence.push_back(std::make_unique<ProbeThunk>());
  ASSERT_OK_AND_ASSIGN(sequence.emplace_back(), MakeYnnThunk(entry_add));
  sequence.push_back(std::make_unique<ProbeThunk>());

  ThunkSequence call_seq;
  ASSERT_OK_AND_ASSIGN(call_seq.emplace_back(), MakeYnnThunk(call_f));
  call_seq.push_back(std::make_unique<ProbeThunk>());
  ASSERT_OK_AND_ASSIGN(sequence.emplace_back(),
                       CallThunk::Create({"call"}, std::move(call_seq)));

  std::vector<ThunkSequence> branches(1);
  branches[0].push_back(std::make_unique<ProbeThunk>());
  ASSERT_OK_AND_ASSIGN(
      sequence.emplace_back(),
      ConditionalThunk::Create({"cond"}, pred_slice_, std::move(branches)));

  ThunkSequence while_cond;
  while_cond.push_back(std::make_unique<ProbeThunk>());
  ThunkSequence while_body;
  while_body.push_back(std::make_unique<ProbeThunk>());
  ASSERT_OK_AND_ASSIGN(
      sequence.emplace_back(),
      WhileThunk::Create({"while"}, pred_slice_, std::move(while_cond),
                         std::move(while_body)));

  ThunkSequenceSerDesProtobuf serdes(module.get(), &allocations_);
  ASSERT_OK_AND_ASSIGN(ThunkSequenceProto proto, serdes.ToProto(sequence));

  std::vector<ProbeObservation> observations;
  g_probe_observations = &observations;
  absl::StatusOr<std::unique_ptr<ThunkSequence>> result =
      serdes.FromProto(proto);
  g_probe_observations = nullptr;
  ASSERT_OK(result);

  ASSERT_EQ(observations.size(), 6);
  for (const ProbeObservation& obs : observations) {
    EXPECT_EQ(obs.context, observations[0].context);
  }
  EXPECT_FALSE(observations[0].index_populated);
  EXPECT_FALSE(observations[1].index_populated);
  EXPECT_TRUE(observations[2].index_populated);
  EXPECT_TRUE(observations[3].index_populated);
  EXPECT_TRUE(observations[4].index_populated);
  EXPECT_TRUE(observations[5].index_populated);

  // A subsequent FromProto call starts with a fresh, unpopulated context.
  ThunkSequence probe_only;
  probe_only.push_back(std::make_unique<ProbeThunk>());
  ASSERT_OK_AND_ASSIGN(ThunkSequenceProto probe_proto,
                       serdes.ToProto(probe_only));
  observations.clear();
  g_probe_observations = &observations;
  absl::StatusOr<std::unique_ptr<ThunkSequence>> probe_result =
      serdes.FromProto(probe_proto);
  g_probe_observations = nullptr;
  ASSERT_OK(probe_result);
  ASSERT_EQ(observations.size(), 1);
  EXPECT_FALSE(observations[0].index_populated);

  // Once populated, the cached map is reused rather than rebuilt.
  ASSERT_OK_AND_ASSIGN(
      ThunkSerDesRegistry::FromProtoFn from_proto,
      ThunkSerDesRegistry::Get().GetFromProtoFn(Thunk::Kind::kYnnFusion));
  const ThunkProto& call_ynn_proto =
      proto.thunks(3).call_thunk().called_sequence().thunks(0);
  HloDeserializationContext context{module.get()};
  std::vector<std::shared_ptr<Resource>> resources;
  ASSERT_OK(from_proto(call_ynn_proto, allocations_, context, &resources));
  ASSERT_TRUE(context.computations_by_id.has_value());
  context.computations_by_id->erase(call_f->parent()->unique_id());
  EXPECT_THAT(from_proto(call_ynn_proto, allocations_, context, &resources),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("not found in the HLO module")));
}

TEST_F(YnnFusionThunkSerDesTest, ConcurrentFromProtoCallsAreIndependent) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloText));
  const HloInstruction* call_f = Find(*module, "called_comp", "call_f");
  ASSERT_OK_AND_ASSIGN(ThunkSequence sequence, MakeSingleYnnSequence(call_f));

  const ThunkSequenceSerDesProtobuf serdes(module.get(), &allocations_);
  ASSERT_OK_AND_ASSIGN(ThunkSequenceProto proto, serdes.ToProto(sequence));

  constexpr int kNumThreads = 4;
  std::vector<absl::StatusOr<std::unique_ptr<ThunkSequence>>> results(
      kNumThreads);
  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "ynn_serdes",
                                 kNumThreads);
    for (int i = 0; i < kNumThreads; ++i) {
      pool.Schedule([&, i] { results[i] = serdes.FromProto(proto); });
    }
  }
  for (absl::StatusOr<std::unique_ptr<ThunkSequence>>& result : results) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<ThunkSequence> deserialized,
                         std::move(result));
    ASSERT_EQ(deserialized->size(), 1);
    ExpectMatches(*(*deserialized)[0], call_f, false);
  }
}

TEST_F(YnnFusionThunkSerDesTest, RejectsNullModuleAndMissingInstructionIds) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloText));
  HloComputation* entry = module->entry_computation();
  HloComputation* callee = module->GetComputationWithName("called_comp");
  HloInstruction* dead_f = entry->GetInstructionWithName("dead_f");
  const int64_t removed_id = dead_f->unique_id();
  ASSERT_OK_AND_ASSIGN(ThunkSequence sequence, MakeSingleYnnSequence(dead_f));

  ThunkSequenceSerDesProtobuf serdes(module.get(), &allocations_);
  ASSERT_OK_AND_ASSIGN(ThunkSequenceProto proto, serdes.ToProto(sequence));

  ThunkSequenceSerDesProtobuf null_module_serdes(/*hlo_module=*/nullptr,
                                                 &allocations_);
  EXPECT_THAT(null_module_serdes.FromProto(proto),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("HLO module is required")));

  // Remove without Cleanup() to leave a null slot at `removed_id`'s local ID.
  ASSERT_OK(entry->RemoveInstruction(dead_f));

  const int64_t missing_ids[] = {
      -1,
      removed_id,
      HloInstruction::CalculateUniqueId(entry->unique_id(), 999999),
      HloInstruction::CalculateUniqueId(callee->unique_id(), 999999),
      HloInstruction::CalculateUniqueId(999999, 0),
  };
  for (int64_t missing_id : missing_ids) {
    SCOPED_TRACE(missing_id);
    proto.mutable_thunks(0)->mutable_ynn_fusion_thunk()->set_instruction_id(
        missing_id);
    EXPECT_THAT(serdes.FromProto(proto),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("not found in the HLO module")));
  }
}

}  // namespace
}  // namespace xla::cpu
