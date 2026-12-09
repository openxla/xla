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

#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/tsl/protobuf/dnn.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::stream_executor::dnn::ConvolutionKind;

TEST(CudnnSupportUtilsTest, CudnnConvKindToProto) {
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kBackwardFilter),
            ConvolutionKind::BACKWARD_FILTER);
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kBackwardInput),
            ConvolutionKind::BACKWARD_DATA);
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kForward),
            ConvolutionKind::FORWARD);
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kForwardActivation),
            ConvolutionKind::FORWARD_BIAS_ACTIVATION);
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kForwardGraph),
            ConvolutionKind::FORWARD_GRAPH);
}

TEST(CudnnSupportUtilsTest, CudnnConvKindFromProto) {
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::BACKWARD_FILTER),
              IsOkAndHolds(CudnnConvKind::kBackwardFilter));
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::BACKWARD_DATA),
              IsOkAndHolds(CudnnConvKind::kBackwardInput));
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::FORWARD),
              IsOkAndHolds(CudnnConvKind::kForward));
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::FORWARD_BIAS_ACTIVATION),
              IsOkAndHolds(CudnnConvKind::kForwardActivation));
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::FORWARD_GRAPH),
              IsOkAndHolds(CudnnConvKind::kForwardGraph));

  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::INVALID),
              StatusIs(absl::StatusCode::kInternal));
}

class CudnnSupportUtilsHloTest : public HloHardwareIndependentTestBase {};

TEST_F(CudnnSupportUtilsHloTest, FindFmhaFwdScoreModComputationSucceeds) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule TestModule

    score_mod_fwd {
      score = f32[1,2,32,32] parameter(0)
      bias = f32[1,2,32,32] parameter(1)
      ROOT out = f32[1,2,32,32] add(score, bias)
    }

    score_mod_bwd {
      grad = f32[1,2,32,32] parameter(0)
      ROOT out = f32[1,2,32,32] negate(grad)
    }

    ENTRY main {
      q = bf16[1,2,32,64] parameter(0)
      k = bf16[1,2,32,64] parameter(1)
      v = bf16[1,2,32,64] parameter(2)
      bias = f32[1,2,32,32] parameter(3)
      d_o = bf16[1,2,32,64] parameter(4)
      fwd = (bf16[1,2,32,64], f32[1,2,32], u8[0]) custom-call(q, k, v, bias),
        custom_call_target="__cudnn$fmhaSoftmax",
        called_computations={score_mod_fwd}
      fwd_out = bf16[1,2,32,64] get-tuple-element(fwd), index=0
      stats = f32[1,2,32] get-tuple-element(fwd), index=1
      bwd = (bf16[1,2,32,64], bf16[1,2,32,64], bf16[1,2,32,64], u8[128])
        custom-call(q, k, v, stats, d_o, fwd_out, bias),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd}
      ROOT dq = bf16[1,2,32,64] get-tuple-element(bwd), index=0
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* bwd = FindInstruction(module.get(), "bwd");
  ASSERT_NE(bwd, nullptr);

  ASSERT_OK_AND_ASSIGN(const HloComputation* found_fwd_comp,
                       FindFmhaFwdScoreModComputation(*bwd));
  EXPECT_EQ(found_fwd_comp->root_instruction()->opcode(), HloOpcode::kAdd);
}

TEST_F(CudnnSupportUtilsHloTest,
       FindFmhaFwdScoreModComputationMissingFwdCallReturnsError) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule TestModule

    score_mod_bwd {
      grad = f32[1,2,32,32] parameter(0)
      ROOT out = f32[1,2,32,32] negate(grad)
    }

    ENTRY main {
      q = bf16[1,2,32,64] parameter(0)
      k = bf16[1,2,32,64] parameter(1)
      v = bf16[1,2,32,64] parameter(2)
      stats = f32[1,2,32] parameter(3)
      d_o = bf16[1,2,32,64] parameter(4)
      fwd_out = bf16[1,2,32,64] parameter(5)
      bias = f32[1,2,32,32] parameter(6)
      bwd = (bf16[1,2,32,64], bf16[1,2,32,64], bf16[1,2,32,64], u8[128])
        custom-call(q, k, v, stats, d_o, fwd_out, bias),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd}
      ROOT dq = bf16[1,2,32,64] get-tuple-element(bwd), index=0
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* bwd = FindInstruction(module.get(), "bwd");
  ASSERT_NE(bwd, nullptr);

  EXPECT_THAT(FindFmhaFwdScoreModComputation(*bwd),
              StatusIs(absl::StatusCode::kInternal));
}

}  // namespace
}  // namespace xla::gpu
