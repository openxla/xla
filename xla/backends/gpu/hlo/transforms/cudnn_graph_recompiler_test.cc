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

#include "xla/backends/gpu/hlo/transforms/cudnn_graph_recompiler.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/buffer_assignment.pb.h"
#include "xla/service/shaped_slice.pb.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/abi/executable_abi_version.pb.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

constexpr absl::string_view kTestHlo = R"hlo(
  HloModule test
  cudnn_fusion {
    p0 = f32[32,32] parameter(0)
    p1 = f32[32,32] parameter(1)
    ROOT dot = f32[32,32] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }
  ENTRY main {
    p0 = f32[32,32] parameter(0)
    p1 = f32[32,32] parameter(1)
    ROOT f1 = f32[32,32] fusion(p0, p1), kind=kCustom, calls=cudnn_fusion, backend_config={"fusion_backend_config":{"kind":"__cudnn$fusion"}}
  }
)hlo";

// Minimal UBJSON objects with `cudnn_backend_version` strings.
constexpr absl::string_view kUbjson9150 =
    "{i\x15"
    "cudnn_backend_versionSi\x06"
    "9.15.0}";
constexpr absl::string_view kUbjson9251 =
    "{i\x15"
    "cudnn_backend_versionSi\x06"
    "9.25.1}";

se::DeviceDescription CudaDevice(se::SemanticVersion dnn_version) {
  se::DeviceDescription desc;
  desc.set_gpu_compute_capability(se::CudaComputeCapability::Hopper());
  desc.set_dnn_version(dnn_version);
  return desc;
}

ThunkProto MakeCudnnThunkProto(absl::string_view fp, int64_t workspace_size = 0,
                               bool has_workspace_arg = false) {
  ThunkProto thunk;
  CudnnThunkProto* cudnn = thunk.mutable_cudnn_thunk();
  cudnn->set_fingerprint(fp);
  ShapedSliceProto* arg0 = cudnn->add_args();
  arg0->mutable_slice()->set_offset(0);
  arg0->mutable_slice()->set_size(128);
  *arg0->mutable_shape() = ShapeUtil::MakeShape(F32, {32}).ToProto();
  cudnn->add_output_args(false);
  if (has_workspace_arg) {
    ShapedSliceProto* ws = cudnn->add_args();
    ws->mutable_slice()->set_offset(128);
    ws->mutable_slice()->set_size(workspace_size);
    *ws->mutable_shape() = ShapeUtil::MakeShape(S8, {workspace_size}).ToProto();
    cudnn->add_output_args(true);
  }
  cudnn->mutable_target_device()->set_core_count(132);
  cudnn->mutable_target_device()->set_serialized_device_properties("{}");
  return thunk;
}

void SetExecutableAbiCudnnVersion(GpuExecutableProto& proto,
                                  absl::string_view cudnn_version) {
  auto* abi = proto.mutable_executable_abi_version();
  abi->set_platform_name("CUDA");
  abi->mutable_cuda_platform_version()->set_cudnn_version(cudnn_version);
}

using CudnnGraphRecompilerTest = HloHardwareIndependentTestBase;

TEST_F(CudnnGraphRecompilerTest, SkipsEarlyExitsWithoutMutatingProto) {
  const se::DeviceDescription cuda_9_25 = CudaDevice({9, 25, 1});
  se::DeviceDescription rocm;
  rocm.set_gpu_compute_capability(
      se::GpuComputeCapability(se::RocmComputeCapability("gfx942")));
  rocm.set_dnn_version({9, 25, 1});

  auto check_noop = [&](const se::DeviceDescription& desc,
                        GpuExecutableProto proto, bool with_thunk = true) {
    SetExecutableAbiCudnnVersion(proto, "9.15.0");
    if (with_thunk) {
      *proto.add_thunks() = MakeCudnnThunkProto("fp");
    }
    const std::string before_abi =
        proto.executable_abi_version().cuda_platform_version().cudnn_version();
    ASSERT_OK(RecompileCudnnGraphsIfNeeded(proto, desc, DebugOptions()));
    EXPECT_EQ(
        proto.executable_abi_version().cuda_platform_version().cudnn_version(),
        before_abi);
    if (with_thunk) {
      EXPECT_TRUE(proto.thunks(0).cudnn_thunk().has_target_device());
    }
  };
  auto proto_with_graph = [](absl::string_view graph) {
    GpuExecutableProto proto;
    (*proto.mutable_dnn_compiled_graphs())["fp"] = std::string(graph);
    return proto;
  };

  check_noop(cuda_9_25, GpuExecutableProto{});
  check_noop(rocm, proto_with_graph(kUbjson9150));
  check_noop(CudaDevice({0, 0, 0}), proto_with_graph(kUbjson9150));
  check_noop(cuda_9_25, proto_with_graph(""));
  check_noop(cuda_9_25, proto_with_graph("not_ubjson"));
  check_noop(cuda_9_25, proto_with_graph("{i\x05"
                                         "otherSi\x05"
                                         "1.2.3}"));
  check_noop(cuda_9_25, proto_with_graph("{i\x15"
                                         "cudnn_backend_versioni\x5a}"));
  check_noop(cuda_9_25, proto_with_graph(kUbjson9150), /*with_thunk=*/false);

  // Compute capability mismatch is skipped so FromProto returns its error.
  GpuExecutableProto cc_mismatch = proto_with_graph(kUbjson9150);
  *cc_mismatch.mutable_gpu_compute_capability() =
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere()).ToProto();
  check_noop(cuda_9_25, std::move(cc_mismatch));

  // Matching UBJSON graph version is a no-op even when the ABI stamp is stale.
  GpuExecutableProto stale_abi = proto_with_graph(kUbjson9251);
  SetExecutableAbiCudnnVersion(stale_abi, "9.0.0");
  *stale_abi.add_thunks() = MakeCudnnThunkProto("fp");
  ASSERT_OK(RecompileCudnnGraphsIfNeeded(stale_abi, cuda_9_25, DebugOptions()));
  EXPECT_EQ(stale_abi.executable_abi_version()
                .cuda_platform_version()
                .cudnn_version(),
            "9.0.0");
  EXPECT_TRUE(stale_abi.thunks(0).cudnn_thunk().has_target_device());
}

TEST_F(CudnnGraphRecompilerTest, FailsCleanlyWithoutSnippet) {
  GpuExecutableProto proto;
  SetExecutableAbiCudnnVersion(proto, "9.15.0");
  (*proto.mutable_dnn_compiled_graphs())["fp"] = std::string(kUbjson9150);
  *proto.add_thunks() = MakeCudnnThunkProto("fp", /*workspace_size=*/128,
                                            /*has_workspace_arg=*/true);

  EXPECT_THAT(RecompileCudnnGraphsIfNeeded(proto, CudaDevice({9, 25, 1}),
                                           DebugOptions()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       AllOf(HasSubstr("9.15.0"), HasSubstr("9.25.1"),
                             HasSubstr("fp"))));
  EXPECT_THAT(proto.dnn_compiled_graphs(),
              UnorderedElementsAre(Pair("fp", std::string(kUbjson9150))));
  EXPECT_EQ(proto.thunks(0).cudnn_thunk().args(1).slice().size(), 128);
  EXPECT_TRUE(proto.thunks(0).cudnn_thunk().has_target_device());
  EXPECT_EQ(
      proto.executable_abi_version().cuda_platform_version().cudnn_version(),
      "9.15.0");
}

TEST_F(CudnnGraphRecompilerTest,
       FailsCleanlyWithoutInitializedCudaStreamExecutor) {
  auto module = ParseAndReturnVerifiedModule(kTestHlo).value();
  GpuExecutableProto proto;
  SetExecutableAbiCudnnVersion(proto, "9.15.0");
  (*proto.mutable_dnn_compiled_graphs())["fp"] = std::string(kUbjson9150);
  (*proto.mutable_dnn_compiled_graphs_hlo())["fp"] =
      ExtractCudnnInstructionToModuleProto(*FindInstruction(module.get(), "f1"))
          .value();
  *proto.add_thunks() = MakeCudnnThunkProto("fp");

  se::DeviceDescription unmatched_cuda = CudaDevice({9, 25, 1});
  unmatched_cuda.set_core_count(999999);
  EXPECT_THAT(
      RecompileCudnnGraphsIfNeeded(proto, unmatched_cuda, DebugOptions()),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("No initialized CUDA StreamExecutor")));
  EXPECT_THAT(proto.dnn_compiled_graphs(),
              UnorderedElementsAre(Pair("fp", std::string(kUbjson9150))));
  EXPECT_TRUE(proto.thunks(0).cudnn_thunk().has_target_device());
  EXPECT_EQ(
      proto.executable_abi_version().cuda_platform_version().cudnn_version(),
      "9.15.0");
}

}  // namespace
}  // namespace xla::gpu
