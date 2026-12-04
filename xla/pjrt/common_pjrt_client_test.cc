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

#include "xla/pjrt/common_pjrt_client.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "benchmark/benchmark.h"  // IWYU pragma: keep
#include "tsl/profiler/lib/scoped_memory_debug_annotation.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_raw_client.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/primitive_util.h"
#include "xla/runtime/device_id.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

TEST(TransferIncarnationsTest, EmptySnapshotReturnsNullopt) {
  ASSERT_OK_AND_ASSIGN(auto transfer_incarnations,
                       TransferIncarnations(/*src_process_index=*/1,
                                            /*dst_process_index=*/2, {}));
  EXPECT_FALSE(transfer_incarnations.has_value());
}

TEST(TransferIncarnationsTest, SnapshotKeepsSourceThenDestination) {
  absl::flat_hash_map<TaskId, IncarnationId> incarnations = {
      {TaskId(2), IncarnationId(20)},
      {TaskId(1), IncarnationId(10)},
  };

  ASSERT_OK_AND_ASSIGN(
      auto forward,
      TransferIncarnations(/*src_process_index=*/2, /*dst_process_index=*/1,
                           incarnations));
  ASSERT_TRUE(forward.has_value());
  EXPECT_THAT(*forward, ElementsAre(IncarnationId(20), IncarnationId(10)));

  ASSERT_OK_AND_ASSIGN(
      auto swapped,
      TransferIncarnations(/*src_process_index=*/1, /*dst_process_index=*/2,
                           incarnations));
  ASSERT_TRUE(swapped.has_value());
  EXPECT_THAT(*swapped, ElementsAre(IncarnationId(10), IncarnationId(20)));
}

TEST(TransferIncarnationsTest, SameTaskKeepsBothIncarnations) {
  absl::flat_hash_map<TaskId, IncarnationId> incarnations = {
      {TaskId(3), IncarnationId(7)},
  };

  ASSERT_OK_AND_ASSIGN(
      auto transfer_incarnations,
      TransferIncarnations(/*src_process_index=*/3, /*dst_process_index=*/3,
                           incarnations));
  ASSERT_TRUE(transfer_incarnations.has_value());
  EXPECT_THAT(*transfer_incarnations,
              ElementsAre(IncarnationId(7), IncarnationId(7)));
}

TEST(TransferIncarnationsTest, MissingTaskFails) {
  absl::flat_hash_map<TaskId, IncarnationId> incarnations = {
      {TaskId(1), IncarnationId(10)},
  };

  EXPECT_THAT(TransferIncarnations(/*src_process_index=*/1,
                                   /*dst_process_index=*/2, incarnations),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

template <typename T>
Literal MakePatternLiteral(const Shape& shape, absl::Span<const T> palette) {
  Literal literal(shape);
  absl::Span<T> data = literal.data<T>();
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = palette[i % palette.size()];
  }
  return literal;
}

std::vector<uint8_t> PackLiteralBytes(const Literal& literal) {
  const PrimitiveType element_type = literal.shape().element_type();
  const int bit_width = primitive_util::BitWidth(element_type);
  const size_t num_elements =
      static_cast<size_t>(ShapeUtil::ElementsIn(literal.shape()));
  const size_t packed_bytes = CeilOfRatio<size_t>(num_elements, 8 / bit_width);
  std::vector<uint8_t> packed(packed_bytes, 0);
  absl::Span<const char> src(static_cast<const char*>(literal.untyped_data()),
                             num_elements);
  absl::Span<char> dst(reinterpret_cast<char*>(packed.data()), packed.size());
  primitive_util::PackIntN(element_type, src, dst);
  return packed;
}

TEST(CommonPjRtClientDelinearizeTest, SubBytePackedMatchingMinorToMajor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  const std::vector<s4> s4_palette = {
      s4(-8), s4(-7), s4(-6), s4(-5), s4(-4), s4(-3), s4(-2), s4(-1),
      s4(0),  s4(1),  s4(2),  s4(3),  s4(4),  s4(5),  s4(6),  s4(7)};
  const std::vector<u4> u4_palette = {
      u4(0), u4(1), u4(2),  u4(3),  u4(4),  u4(5),  u4(6),  u4(7),
      u4(8), u4(9), u4(10), u4(11), u4(12), u4(13), u4(14), u4(15)};
  const std::vector<std::vector<int64_t>> dims_cases = {
      {}, {0}, {1}, {3, 5}, {4, 4}};

  for (const std::vector<int64_t>& dims : dims_cases) {
    for (int64_t mem_space :
         {Layout::kDefaultMemorySpace, Layout::kHostMemorySpace}) {
      Shape s4_host_shape = ShapeUtil::MakeShape(S4, dims);
      Literal expected_s4 = MakePatternLiteral<s4>(s4_host_shape, s4_palette);
      std::vector<uint8_t> packed_s4 = PackLiteralBytes(expected_s4);
      Shape s4_device_shape = s4_host_shape;
      s4_device_shape.mutable_layout()->set_element_size_in_bits(4);
      s4_device_shape.mutable_layout()->set_memory_space(mem_space);
      Literal actual_s4(s4_host_shape);
      EXPECT_THAT(common_client->Delinearize(packed_s4, s4_device_shape,
                                             &actual_s4, memory_space),
                  IsOk());
      EXPECT_EQ(actual_s4, expected_s4);

      if (ShapeUtil::ElementsIn(s4_host_shape) % 2 == 1) {
        // Non-zero high-nibble padding in the final packed byte must be masked.
        packed_s4.back() |= 0xF0;
        Literal actual_padded_s4(s4_host_shape);
        EXPECT_THAT(common_client->Delinearize(packed_s4, s4_device_shape,
                                               &actual_padded_s4, memory_space),
                    IsOk());
        EXPECT_EQ(actual_padded_s4, expected_s4);
      }

      Shape u4_host_shape = ShapeUtil::MakeShape(U4, dims);
      Literal expected_u4 = MakePatternLiteral<u4>(u4_host_shape, u4_palette);
      std::vector<uint8_t> packed_u4 = PackLiteralBytes(expected_u4);
      Shape u4_device_shape = u4_host_shape;
      u4_device_shape.mutable_layout()->set_element_size_in_bits(4);
      u4_device_shape.mutable_layout()->set_memory_space(mem_space);
      Literal actual_u4(u4_host_shape);
      EXPECT_THAT(common_client->Delinearize(packed_u4, u4_device_shape,
                                             &actual_u4, memory_space),
                  IsOk());
      EXPECT_EQ(actual_u4, expected_u4);
    }
  }

  const std::vector<s2> s2_palette = {s2(-2), s2(-1), s2(0), s2(1)};
  Shape s2_host_shape = ShapeUtil::MakeShape(S2, {3, 3});
  Literal expected_s2 = MakePatternLiteral<s2>(s2_host_shape, s2_palette);
  std::vector<uint8_t> packed_s2 = PackLiteralBytes(expected_s2);
  Shape s2_device_shape = s2_host_shape;
  s2_device_shape.mutable_layout()->set_element_size_in_bits(2);
  Literal actual_s2(s2_host_shape);
  EXPECT_THAT(common_client->Delinearize(packed_s2, s2_device_shape, &actual_s2,
                                         memory_space),
              IsOk());
  EXPECT_EQ(actual_s2, expected_s2);

  const std::vector<u2> u2_palette = {u2(0), u2(1), u2(2), u2(3)};
  Shape u2_host_shape = ShapeUtil::MakeShape(U2, {3, 3});
  Literal expected_u2 = MakePatternLiteral<u2>(u2_host_shape, u2_palette);
  std::vector<uint8_t> packed_u2 = PackLiteralBytes(expected_u2);
  Shape u2_device_shape = u2_host_shape;
  u2_device_shape.mutable_layout()->set_element_size_in_bits(2);
  Literal actual_u2(u2_host_shape);
  EXPECT_THAT(common_client->Delinearize(packed_u2, u2_device_shape, &actual_u2,
                                         memory_space),
              IsOk());
  EXPECT_EQ(actual_u2, expected_u2);
}

TEST(CommonPjRtClientDelinearizeTest,
     SubBytePackedNonDefaultMatchingMinorToMajor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  Shape col_major_shape = ShapeUtil::MakeShapeWithDenseLayout(
      S4, {3, 5}, /*minor_to_major=*/{0, 1});
  const std::vector<s4> palette = {s4(-8), s4(-5), s4(-1), s4(0),
                                   s4(2),  s4(4),  s4(7)};
  Literal expected = MakePatternLiteral<s4>(col_major_shape, palette);
  std::vector<uint8_t> packed = PackLiteralBytes(expected);

  Shape device_shape = col_major_shape;
  device_shape.mutable_layout()->set_element_size_in_bits(4);
  device_shape.mutable_layout()->set_memory_space(Layout::kHostMemorySpace);

  Literal actual(col_major_shape);
  EXPECT_THAT(
      common_client->Delinearize(packed, device_shape, &actual, memory_space),
      IsOk());
  EXPECT_EQ(actual, expected);
}

TEST(CommonPjRtClientDelinearizeTest, SubBytePackedTransposedMinorToMajor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  Literal row_major = LiteralUtil::CreateR2<s4>(
      {{s4(-8), s4(-3), s4(1)}, {s4(2), s4(5), s4(7)}});
  std::vector<uint8_t> packed = PackLiteralBytes(row_major);

  Shape device_shape = ShapeUtil::MakeShapeWithDenseLayout(
      S4, {2, 3}, /*minor_to_major=*/{1, 0});
  device_shape.mutable_layout()->set_element_size_in_bits(4);

  Literal actual(ShapeUtil::MakeShapeWithDenseLayout(
      S4, {2, 3}, /*minor_to_major=*/{0, 1}));
  EXPECT_THAT(
      common_client->Delinearize(packed, device_shape, &actual, memory_space),
      IsOk());
  // In {0, 1} layout, dimension 0 is minor: (0,0), (1,0), (0,1), (1,1), ...
  EXPECT_THAT(actual.data<s4>(),
              ElementsAre(s4(-8), s4(2), s4(-3), s4(5), s4(1), s4(7)));
}

TEST(CommonPjRtClientDelinearizeTest, HostMemorySpaceMatchingMinorToMajor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  Literal expected =
      LiteralUtil::CreateR2<float>({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
  Shape device_shape = expected.shape();
  device_shape.mutable_layout()->set_memory_space(Layout::kHostMemorySpace);

  absl::Span<const uint8_t> src_bytes(
      static_cast<const uint8_t*>(expected.untyped_data()),
      expected.size_bytes());
  Literal actual(expected.shape());
  EXPECT_THAT(common_client->Delinearize(src_bytes, device_shape, &actual,
                                         memory_space),
              IsOk());
  EXPECT_EQ(actual, expected);

  Shape empty_shape = ShapeUtil::MakeShape(F32, {0});
  Shape empty_device_shape = empty_shape;
  empty_device_shape.mutable_layout()->set_memory_space(
      Layout::kHostMemorySpace);
  Literal actual_empty(empty_shape);
  EXPECT_THAT(common_client->Delinearize(absl::Span<const uint8_t>(),
                                         empty_device_shape, &actual_empty,
                                         memory_space),
              IsOk());
  EXPECT_EQ(actual_empty, Literal(empty_shape));
}

TEST(CommonPjRtClientDelinearizeTest,
     SubByteHostMemoryForDeviceManagerRoundTrip) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtHostMemoryForDeviceManager* manager =
      client->GetPjRtHostMemoryForDeviceManager();
  ASSERT_NE(manager, nullptr);

  const std::vector<s4> palette = {s4(-8), s4(-5), s4(-1), s4(0),
                                   s4(2),  s4(4),  s4(7)};
  Shape host_shape = ShapeUtil::MakeShape(S4, {3, 5});
  Shape device_shape = host_shape;
  device_shape.mutable_layout()->set_element_size_in_bits(4);
  Literal expected = MakePatternLiteral<s4>(host_shape, palette);

  ASSERT_OK_AND_ASSIGN(
      PjRtChunk device_chunk,
      manager->ToDeviceLayout(expected.untyped_data(), expected.size_bytes(),
                              host_shape, device_shape));
  Literal actual(host_shape);
  EXPECT_THAT(manager->ToHostLayout(device_chunk.data(), device_chunk.size(),
                                    device_shape, actual.untyped_data(),
                                    actual.size_bytes(), host_shape),
              IsOk());
  EXPECT_EQ(actual, expected);
}

TEST(CommonPjRtClientDelinearizeTest,
     SubByteBufferFromHostLiteralToLiteralRoundTrip) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  const std::vector<s4> palette = {s4(-8), s4(-5), s4(-1), s4(0),
                                   s4(2),  s4(4),  s4(7)};
  Shape host_shape = ShapeUtil::MakeShape(S4, {3, 5});
  Literal expected = MakePatternLiteral<s4>(host_shape, palette);

  for (PjRtMemorySpace* memory_space : client->memory_spaces()) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                         client->BufferFromHostLiteral(expected, memory_space));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> actual,
                         buffer->ToLiteral().Await());
    EXPECT_EQ(*actual, expected);

    Layout col_major_device_layout = LayoutUtil::MakeLayout({0, 1});
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> col_major_buffer,
                         client->BufferFromHostLiteral(
                             expected, memory_space, &col_major_device_layout));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> col_major_to_default,
                         col_major_buffer->ToLiteral().Await());
    EXPECT_EQ(*col_major_to_default, expected);

    Literal col_major_literal(ShapeUtil::MakeShapeWithDenseLayout(
        S4, {3, 5}, /*minor_to_major=*/{0, 1}));
    ASSERT_OK(col_major_buffer->ToLiteral(&col_major_literal).Await());
    EXPECT_EQ(col_major_literal, expected.Relayout(col_major_device_layout));
  }
}

TEST(CommonPjRtClientExecuteTest,
     MultiOutputBatchingPreservesAliasingMemorySpacesAndAnnotations) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * default_space,
                       device->default_memory_space());
  PjRtMemorySpace* pinned_host_space = nullptr;
  for (PjRtMemorySpace* ms : device->memory_spaces()) {
    if (ms->kind() == "pinned_host") {
      pinned_host_space = ms;
      break;
    }
  }
  ASSERT_NE(pinned_host_space, nullptr);

  constexpr absl::string_view kProgram = R"hlo(
    HloModule multi_output_batching, input_output_alias={ {1}: (0, {}, must-alias) }

    ENTRY main {
      p0 = s32[4]{0} parameter(0)
      p1 = s32[2]{0} parameter(1)
      c1 = s32[4]{0} constant({1, 2, 3, 4})
      c10 = s32[2]{0} constant({10, 20})
      out1 = s32[4]{0} add(p0, c1)
      host0 = s32[2]{0:S(5)} copy(p1)
      c10_host = s32[2]{0:S(5)} copy(c10)
      out0 = s32[2]{0:S(5)} add(host0, c10_host)
      out2 = s32[4]{0} multiply(out1, c1)
      out3 = s32[2]{0:S(5)} subtract(out0, c10_host)
      ROOT tuple = (s32[2]{0:S(5)}, s32[4]{0}, s32[4]{0}, s32[2]{0:S(5)})
          tuple(out0, out1, out2, out3)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, CompileOptions{}));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> arg0,
      client->BufferFromHostLiteral(
          LiteralUtil::CreateR1<int32_t>({10, 20, 30, 40}), default_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> arg1,
      client->BufferFromHostLiteral(LiteralUtil::CreateR1<int32_t>({5, 6}),
                                    default_space));

  tsl::profiler::ScopedMemoryDebugAnnotation outer_anno(
      "outer_op", /*step_id=*/42, "outer_region", /*data_type=*/7,
      []() { return std::string("outer_shape"); });

  ExecuteOptions execute_options = {};
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<PjRtBuffer>> results,
                       executable->ExecuteSharded({arg0.get(), arg1.get()},
                                                  device, execute_options));

  const tsl::profiler::MemoryDebugAnnotation& restored_anno =
      tsl::profiler::ScopedMemoryDebugAnnotation::CurrentAnnotation();
  EXPECT_EQ(restored_anno.pending_op_name, "outer_op");
  EXPECT_EQ(restored_anno.pending_step_id, 42);
  EXPECT_EQ(restored_anno.pending_region_type, "outer_region");
  EXPECT_EQ(restored_anno.pending_data_type, 7);
  EXPECT_EQ(restored_anno.pending_shape_func(0), "outer_shape");

  ASSERT_EQ(results.size(), 4);
  EXPECT_TRUE(arg0->IsDeleted());
  EXPECT_FALSE(arg1->IsDeleted());
  EXPECT_EQ(results[0]->memory_space(), pinned_host_space);
  EXPECT_EQ(results[1]->memory_space(), default_space);
  EXPECT_EQ(results[2]->memory_space(), default_space);
  EXPECT_EQ(results[3]->memory_space(), pinned_host_space);

  // Deleting individual outputs leaves remaining outputs in both memory spaces
  // intact.
  results[0]->Delete();
  results[1]->Delete();

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out2,
                       results[2]->ToLiteral().Await());
  EXPECT_THAT(out2->data<int32_t>(), ElementsAre(11, 44, 99, 176));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out3,
                       results[3]->ToLiteral().Await());
  EXPECT_THAT(out3->data<int32_t>(), ElementsAre(5, 6));
}

TEST(ExternalBufferAccessTest, CreateBufferFromExternalWriteWaitsForFuture) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  constexpr absl::string_view kAddOne = R"hlo(
    HloModule add_one
    ENTRY main {
      p0 = s32[4]{0} parameter(0)
      c = s32[4]{0} constant({1, 2, 3, 4})
      ROOT out = s32[4]{0} add(p0, c)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kAddOne, {}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      client->CompileAndLoad(XlaComputation(hlo_module->ToProto()),
                             CompileOptions{}));

  auto [write_promise, write_future] = MakePromise<>();
  PjRtRawBufferRef captured_raw;
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->CreateBufferFromExternalWrite(
                           shape, memory_space,
                           [&, write_future = std::move(write_future)](
                               PjRtRawBufferRef raw) mutable -> Future<> {
                             captured_raw = std::move(raw);
                             return std::move(write_future);
                           }));
  ASSERT_NE(captured_raw, nullptr);
  EXPECT_FALSE(buffer->GetReadyFuture().IsReady());

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<PjRtBuffer>> results,
      executable->ExecuteSharded({buffer.get()}, device, ExecuteOptions{}));
  ASSERT_EQ(results.size(), 1);
  Future<std::shared_ptr<Literal>> out_future = results[0]->ToLiteral();
  EXPECT_FALSE(out_future.IsReady());

  const int32_t kSrc[4] = {10, 20, 30, 40};
  EXPECT_THAT(
      captured_raw->CopyRawHostToDevice(kSrc, /*offset=*/0, sizeof(kSrc))
          .Await(),
      IsOk());
  write_promise.Set();

  EXPECT_THAT(buffer->GetReadyFuture().Await(), IsOk());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out, out_future.Await());
  EXPECT_THAT(out->data<int32_t>(), ElementsAre(11, 22, 33, 44));
}

TEST(ExternalBufferAccessTest, CreateBufferFromExternalWriteErrorPoisons) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  auto [write_promise, write_future] = MakePromise<>();
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->CreateBufferFromExternalWrite(
          shape, memory_space,
          [write_future = std::move(write_future)](PjRtRawBufferRef) mutable {
            return std::move(write_future);
          }));

  Future<> ready = buffer->GetReadyFuture();
  EXPECT_FALSE(ready.IsReady());
  write_promise.Set(absl::UnavailableError("short external write"));
  EXPECT_THAT(ready.Await(), StatusIs(absl::StatusCode::kUnavailable));
}

TEST(ExternalBufferAccessTest,
     CreateBufferFromExternalWriteKeepsMemoryUntilWriteCompletes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  auto [write_promise, write_future] = MakePromise<>();
  void* raw_host_ptr = nullptr;
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->CreateBufferFromExternalWrite(
                           shape, memory_space,
                           [&, write_future = std::move(write_future)](
                               PjRtRawBufferRef raw) mutable -> Future<> {
                             raw_host_ptr = raw->GetHostPointer();
                             return std::move(write_future);
                           }));
  ASSERT_NE(raw_host_ptr, nullptr);

  // Deleting the PjRtBuffer while the external write is still in flight must
  // not free the underlying allocation until write_future resolves.
  buffer->Delete();
  const int32_t kSrc[4] = {1, 2, 3, 4};
  std::memcpy(raw_host_ptr, kSrc, sizeof(kSrc));
  write_promise.Set();
}

TEST(ExternalBufferAccessTest,
     RawBufferUsageWaitsForDefinitionAndDelaysDonatingExecute) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  constexpr absl::string_view kDonatingAdd = R"hlo(
    HloModule donating_add, input_output_alias={ {}: (0, {}, must-alias) }
    ENTRY main {
      p0 = s32[4]{0} parameter(0)
      c = s32[4]{0} constant({1, 1, 1, 1})
      ROOT out = s32[4]{0} add(p0, c)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kDonatingAdd, {}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      client->CompileAndLoad(XlaComputation(hlo_module->ToProto()),
                             CompileOptions{}));

  auto [def_promise, def_future] = MakePromise<>();
  PjRtRawBufferRef src_raw;
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src,
                       client->CreateBufferFromExternalWrite(
                           shape, memory_space,
                           [&, def_future = std::move(def_future)](
                               PjRtRawBufferRef raw) mutable {
                             src_raw = std::move(raw);
                             return std::move(def_future);
                           }));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::RawBufferUsage> usage,
                       src->AcquireRawBufferUsage());
  ASSERT_NE(usage->raw_buffer(), nullptr);
  Future<> defined = usage->defined();
  EXPECT_FALSE(defined.IsReady());

  // Enqueue an in-place donating Execute() while the usage is still active.
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<PjRtBuffer>> donated_out,
      executable->ExecuteSharded({src.get()}, device, ExecuteOptions{}));
  EXPECT_TRUE(src->IsDeleted());
  EXPECT_FALSE(donated_out[0]->GetReadyFuture().IsReady());

  // Complete src's definition: `defined` becomes ready and the reader sees the
  // pre-donation contents, while the donating Execute() still waits for the
  // usage to end.
  const int32_t kInitial[4] = {10, 20, 30, 40};
  ASSERT_THAT(
      src_raw->CopyRawHostToDevice(kInitial, /*offset=*/0, sizeof(kInitial))
          .Await(),
      IsOk());
  def_promise.Set();
  ASSERT_THAT(defined.Await(), IsOk());
  int32_t observed[4] = {0, 0, 0, 0};
  ASSERT_THAT(
      usage->raw_buffer()
          ->CopyRawDeviceToHost(observed, /*offset=*/0, sizeof(observed))
          .Await(),
      IsOk());
  EXPECT_THAT(observed, ElementsAre(10, 20, 30, 40));
  EXPECT_FALSE(donated_out[0]->GetReadyFuture().IsReady());

  // Destroying the usage ends it and unblocks the donating Execute().
  usage.reset();
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> final_out,
                       donated_out[0]->ToLiteral().Await());
  EXPECT_THAT(final_out->data<int32_t>(), ElementsAre(11, 21, 31, 41));
}

TEST(ExternalBufferAccessTest, RawBufferUsageKeepsMemoryAcrossDelete) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(
          LiteralUtil::CreateR1<int32_t>({7, 8, 9, 10}), memory_space));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::RawBufferUsage> usage,
                       buffer->AcquireRawBufferUsage());
  ASSERT_NE(usage->raw_buffer(), nullptr);
  EXPECT_THAT(usage->defined().Await(), IsOk());
  const void* raw_host_ptr = usage->raw_buffer()->GetHostPointer();
  ASSERT_NE(raw_host_ptr, nullptr);

  // Drop the PjRtBuffer before reading through the raw buffer. The usage keeps
  // the memory alive.
  buffer->Delete();
  int32_t copied[4] = {0, 0, 0, 0};
  std::memcpy(copied, raw_host_ptr, sizeof(copied));
  EXPECT_THAT(copied, ElementsAre(7, 8, 9, 10));
}

TEST(ExternalBufferAccessTest, AcquireRawBufferUsageFailsOnDeletedBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(LiteralUtil::CreateR1<int32_t>({1, 2}),
                                    memory_space));
  buffer->Delete();

  EXPECT_THAT(buffer->AcquireRawBufferUsage(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ExternalBufferAccessTest,
     CreateBufferFromExternalWriteRejectsNonArrayShape) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  bool called = false;
  EXPECT_THAT(client->CreateBufferFromExternalWrite(
                  ShapeUtil::MakeTokenShape(), memory_space,
                  [&](PjRtRawBufferRef) -> Future<> {
                    called = true;
                    return absl::OkStatus();
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(called);
}

// NOLINTBEGIN(misc-include-cleaner): benchmark/benchmark.h is the public
// umbrella header across internal and OSS Google Benchmark versions.
void BM_DelinearizeInt4(benchmark::State& state) {
  const int64_t num_elements = state.range(0);
  absl::StatusOr<std::unique_ptr<PjRtClient>> client =
      GetXlaPjrtCpuClient(CpuClientOptions{});
  CHECK_OK(client);
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client->get());
  absl::StatusOr<PjRtMemorySpace*> memory_space =
      (*client)->addressable_devices()[0]->default_memory_space();
  CHECK_OK(memory_space);

  Shape host_shape = ShapeUtil::MakeShape(S4, {num_elements});
  Shape device_shape = host_shape;
  device_shape.mutable_layout()->set_element_size_in_bits(4);

  const size_t packed_bytes =
      static_cast<size_t>(CeilOfRatio<int64_t>(num_elements, 2));
  std::vector<uint8_t> packed(packed_bytes, 0x78);
  Literal literal(host_shape);

  for (auto _ : state) {
    CHECK_OK(common_client->Delinearize(packed, device_shape, &literal,
                                        *memory_space));
    benchmark::DoNotOptimize(literal.untyped_data());
    benchmark::ClobberMemory();
  }
  state.SetBytesProcessed(state.iterations() * num_elements);
}

BENCHMARK(BM_DelinearizeInt4)->Arg(4096)->Arg(1 << 20)->Arg(64 << 20);
// NOLINTEND(misc-include-cleaner)

TEST(PjRtOnceCallbackTest, InvokesAndDestroysAcrossCApi) {
  int invoked_count = 0;
  auto token = std::make_shared<int>(42);
  std::weak_ptr<int> weak_token = token;

  PjRtOnceCallbackRef cb =
      MakeOnceCallback([&invoked_count, token = std::move(token)]() {
        EXPECT_EQ(*token, 42);
        ++invoked_count;
      });
  ASSERT_NE(cb, nullptr);

  PJRT_OnceCallback* raw = cb.release();
  EXPECT_EQ(cb, nullptr);
  ASSERT_NE(raw, nullptr);
  EXPECT_FALSE(weak_token.expired());

  PjRtOnceCallbackRef restored(static_cast<PjRtOnceCallbackInterface*>(raw));
  PjRtOnceCallbackInterface::Invoke(std::move(restored));
  EXPECT_EQ(restored, nullptr);
  EXPECT_EQ(invoked_count, 1);
  EXPECT_TRUE(weak_token.expired());
}

TEST(PjRtOnceCallbackTest, DestroysWithoutInvokingWhenDropped) {
  bool invoked = false;
  auto token = std::make_shared<int>(7);
  std::weak_ptr<int> weak_token = token;

  {
    PjRtOnceCallbackRef cb = MakeOnceCallback(
        [&invoked, token = std::move(token)]() { invoked = true; });
    PJRT_OnceCallback* raw = cb.release();
    PjRtOnceCallbackRef restored(static_cast<PjRtOnceCallbackInterface*>(raw));
    EXPECT_FALSE(weak_token.expired());
  }

  EXPECT_FALSE(invoked);
  EXPECT_TRUE(weak_token.expired());
}

TEST(PjRtOnceCallbackTest, EmptyCallablesProduceNullHandle) {
  void (*null_fn)() = nullptr;
  EXPECT_EQ(MakeOnceCallback(nullptr), nullptr);
  EXPECT_EQ(MakeOnceCallback(absl::AnyInvocable<void() &&>{}), nullptr);
  EXPECT_EQ(MakeOnceCallback(null_fn), nullptr);
}

TEST(PjRtFulfillAliasRawBufferCallbackTest,
     FulfillsErrorAndDestroysAcrossCApi) {
  absl::Status received_status;
  auto token = std::make_shared<int>(99);
  std::weak_ptr<int> weak_token = token;

  PjRtFulfillAliasRawBufferCallbackRef cb = MakeFulfillAliasRawBufferCallback(
      [&received_status, token = std::move(token)](
          absl::StatusOr<PjRtRawBufferRef> buf_or) -> absl::Status {
        EXPECT_EQ(*token, 99);
        EXPECT_FALSE(buf_or.ok());
        received_status = buf_or.status();
        return received_status;
      });
  ASSERT_NE(cb, nullptr);

  PJRT_FulfillAliasRawBufferCallback* raw = cb.release();
  ASSERT_NE(raw, nullptr);
  EXPECT_FALSE(weak_token.expired());

  PjRtFulfillAliasRawBufferCallbackRef restored(
      static_cast<PjRtFulfillAliasRawBufferCallbackInterface*>(raw));
  PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
      std::move(restored), absl::AbortedError("channel cancelled"));
  EXPECT_THAT(received_status,
              StatusIs(absl::StatusCode::kAborted, "channel cancelled"));
  EXPECT_TRUE(weak_token.expired());
}

TEST(PjRtFulfillAliasRawBufferCallbackTest, NullCApiInputsProduceErrors) {
  absl::Status buf_cb_status;
  PjRtFulfillAliasRawBufferCallbackRef buf_cb =
      MakeFulfillAliasRawBufferCallback(
          [&buf_cb_status](
              absl::StatusOr<PjRtRawBufferRef> buf_or) -> absl::Status {
            buf_cb_status = buf_or.status();
            return buf_cb_status;
          });
  PJRT_FulfillAliasRawBufferCallback* raw_buf_cb = buf_cb.release();
  PJRT_Error* c_err =
      raw_buf_cb->vtable->fulfill_buffer(raw_buf_cb, /*buffer=*/nullptr);
  EXPECT_THAT(pjrt::PjrtErrorToStatus(c_err),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(buf_cb_status, StatusIs(absl::StatusCode::kInvalidArgument));

  absl::Status err_cb_status;
  PjRtFulfillAliasRawBufferCallbackRef err_cb =
      MakeFulfillAliasRawBufferCallback(
          [&err_cb_status](
              absl::StatusOr<PjRtRawBufferRef> buf_or) -> absl::Status {
            err_cb_status = buf_or.status();
            return err_cb_status;
          });
  PJRT_FulfillAliasRawBufferCallback* raw_err_cb = err_cb.release();
  raw_err_cb->vtable->fulfill_error(raw_err_cb, /*error=*/nullptr);
  EXPECT_THAT(err_cb_status, StatusIs(absl::StatusCode::kInternal));
}

TEST(PjRtFulfillAliasRawBufferCallbackTest,
     DestroysWithoutFulfillingWhenDropped) {
  bool invoked = false;
  auto token = std::make_shared<int>(11);
  std::weak_ptr<int> weak_token = token;

  {
    PjRtFulfillAliasRawBufferCallbackRef cb = MakeFulfillAliasRawBufferCallback(
        [&invoked, token = std::move(token)](
            absl::StatusOr<PjRtRawBufferRef>) -> absl::Status {
          invoked = true;
          return absl::OkStatus();
        });
    PJRT_FulfillAliasRawBufferCallback* raw = cb.release();
    PjRtFulfillAliasRawBufferCallbackRef restored(
        static_cast<PjRtFulfillAliasRawBufferCallbackInterface*>(raw));
    EXPECT_FALSE(weak_token.expired());
  }

  EXPECT_FALSE(invoked);
  EXPECT_TRUE(weak_token.expired());
}

TEST(PjRtFulfillAliasRawBufferCallbackTest, EmptyCallableProducesNullHandle) {
  EXPECT_EQ(MakeFulfillAliasRawBufferCallback(nullptr), nullptr);
  EXPECT_EQ(MakeFulfillAliasRawBufferCallback(
                absl::AnyInvocable<absl::Status(
                    absl::StatusOr<PjRtRawBufferRef>) &&>{}),
            nullptr);
}

absl::StatusOr<std::unique_ptr<CommonPjRtClient>> MakeMultiDeviceCpuClient(
    int num_devices) {
  CpuClientOptions options;
  options.cpu_device_count = num_devices;
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtClient> client,
                        GetXlaPjrtCpuClient(options));
  return absl::WrapUnique(absl::down_cast<CommonPjRtClient*>(client.release()));
}

absl::StatusOr<CommonPjRtClient::CopySource> CreateCopySource(PjRtBuffer& buf) {
  return absl::down_cast<CommonPjRtBufferImpl*>(&buf)->CreateCopySource();
}

absl::StatusOr<void*> GetOpaqueDevicePointer(PjRtBuffer& buffer) {
  absl::StatusOr<std::unique_ptr<PjRtBuffer::ExternalReference>> ext_ref =
      buffer.AcquireExternalReference();
  if (!ext_ref.ok()) {
    return ext_ref.status();
  }
  return (*ext_ref)->OpaqueDeviceMemoryDataPointer();
}

TEST(PjRtTwoPhaseCopyTest, FanOutAndEarlySourceDeletion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(3));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem1,
      client->addressable_devices()[1]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem2,
      client->addressable_devices()[2]->default_memory_space());

  const Literal literal =
      LiteralUtil::CreateR2<int32_t>({{1, 2, 3}, {4, 5, 6}});
  const Layout ascending = LayoutUtil::MakeLayout({0, 1});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buf,
      client->BufferFromHostLiteral(literal, mem0, &ascending));

  // Destination 1 is created before acquiring its source handle. Destination 2
  // is created after deleting `src_buf`.
  ASSERT_OK_AND_ASSIGN(
      (auto [dst_buf1, dst1]),
      client->CreateCopyDestination(literal.shape(), mem1, &ascending));
  EXPECT_FALSE(dst_buf1->GetReadyFuture().IsReady());

  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src1,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src2,
                       CreateCopySource(*src_buf));
  src_buf.reset();

  ASSERT_OK_AND_ASSIGN(
      (auto [dst_buf2, dst2]),
      client->CreateCopyDestination(literal.shape(), mem2, &ascending));
  std::move(src1).CopyTo(std::move(dst1));
  std::move(src2).CopyTo(std::move(dst2));

  for (const std::unique_ptr<PjRtBuffer>* dst_buf : {&dst_buf1, &dst_buf2}) {
    EXPECT_EQ((*dst_buf)->on_device_shape().layout(), ascending);
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                         (*dst_buf)->ToLiteral().Await());
    EXPECT_EQ(*out, literal);
  }
}

TEST(PjRtTwoPhaseCopyTest, PendingSource) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(2));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem1,
      client->addressable_devices()[1]->default_memory_space());

  const Literal literal = LiteralUtil::CreateR2<int32_t>({{7, 8}, {9, 10}});
  const PjRtClient::ShapeSpec shape_spec{literal.shape().element_type(),
                                         DimensionVector{2, 2}};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> h2d,
      client->CreateBuffersForAsyncHostToDevice(
          {shape_spec}, /*device_layouts=*/std::nullopt, mem0));
  std::unique_ptr<PjRtBuffer> src_buf = h2d->RetrieveBuffer(0);

  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN((auto [dst_buf, dst]),
                       client->CreateCopyDestination(literal.shape(), mem1,
                                                     /*layout=*/nullptr));
  std::move(src).CopyTo(std::move(dst));
  src_buf.reset();
  EXPECT_FALSE(dst_buf->GetReadyFuture().IsReady());

  auto [h2d_promise, h2d_future] = MakePromise<>();
  ASSERT_OK(h2d->TransferLiteralToBuffer(
      0, literal,
      [promise = std::move(h2d_promise)]() mutable { promise.Set(); }));
  EXPECT_THAT(h2d_future.Await(), IsOk());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                       dst_buf->ToLiteral().Await());
  EXPECT_EQ(*out, literal);
}

TEST(PjRtTwoPhaseCopyTest, DroppedSourceAllowsDonation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(2));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Literal src_lit = LiteralUtil::CreateR1<int32_t>({10, 20});
  const Literal overwrite_lit = LiteralUtil::CreateR1<int32_t>({30, 40});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buf,
                       client->BufferFromHostLiteral(src_lit, mem0));
  {
    ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource unused_src,
                         CreateCopySource(*src_buf));
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> overwrite_buf,
                       client->BufferFromHostLiteral(overwrite_lit, mem0));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> reused,
      overwrite_buf->CopyToMemorySpace(/*donated_dst=*/src_buf.get()));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                       reused->ToLiteral().Await());
  EXPECT_EQ(*out, overwrite_lit);

  EXPECT_THAT(CreateCopySource(*src_buf),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PjRtTwoPhaseCopyTest, DestinationSetErrorAndDrop) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Shape shape = ShapeUtil::MakeShape(S32, {2, 2});

  ASSERT_OK_AND_ASSIGN(
      (auto [failed_buf, failed_dst]),
      client->CreateCopyDestination(shape, mem0, /*layout=*/nullptr));
  std::move(failed_dst).SetError(absl::AbortedError("copy cancelled"));
  EXPECT_THAT(failed_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kAborted,
                       ::testing::HasSubstr("copy cancelled")));

  std::unique_ptr<PjRtBuffer> dropped_buf;
  {
    ASSERT_OK_AND_ASSIGN(
        (auto [buf, dst]),
        client->CreateCopyDestination(shape, mem0, /*layout=*/nullptr));
    dropped_buf = std::move(buf);
  }
  EXPECT_THAT(dropped_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kCancelled,
                       ::testing::HasSubstr("destroyed before fulfillment")));
}

TEST(PjRtTwoPhaseCopyTest, SourceErrorPropagation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(2));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem1,
      client->addressable_devices()[1]->default_memory_space());
  const Shape shape = ShapeUtil::MakeShape(S32, {2, 2});
  const Layout ascending = LayoutUtil::MakeLayout({0, 1});

  // Pending source failing asynchronously after `CopyTo`.
  const PjRtClient::ShapeSpec shape_spec{S32, DimensionVector{2, 2}};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> h2d,
      client->CreateBuffersForAsyncHostToDevice(
          {shape_spec}, /*device_layouts=*/std::nullopt, mem0));
  std::unique_ptr<PjRtBuffer> pending_src_buf = h2d->RetrieveBuffer(0);
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource pending_src,
                       CreateCopySource(*pending_src_buf));
  ASSERT_OK_AND_ASSIGN(
      (auto [pending_dst_buf, pending_dst]),
      client->CreateCopyDestination(shape, mem1, /*layout=*/nullptr));
  std::move(pending_src).CopyTo(std::move(pending_dst));
  h2d->SetBufferError(0, absl::DataLossError("async source error"));
  EXPECT_THAT(pending_dst_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kDataLoss,
                       ::testing::HasSubstr("async source error")));

  // Default-layout `CreateErrorBuffer` forwards its error even when paired with
  // a custom-layout destination.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> error_src,
                       client->CreateErrorBuffer(
                           absl::DataLossError("bad source"), shape, mem0));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src,
                       CreateCopySource(*error_src));
  ASSERT_OK_AND_ASSIGN((auto [dst_buf, dst]),
                       client->CreateCopyDestination(shape, mem1, &ascending));
  std::move(src).CopyTo(std::move(dst));
  EXPECT_THAT(dst_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kDataLoss,
                       ::testing::HasSubstr("bad source")));

  // Source with no backing raw buffer whose error resolves asynchronously.
  auto [error_promise, error_future] = MakePromise<>();
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef error_event,
      client->CreateDeviceEvent(mem0, std::move(error_future)));
  ASSERT_OK_AND_ASSIGN(
      Shape device_shape,
      client->MakeDefaultShapeForMemorySpace(mem0, shape,
                                             /*layout=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> null_raw_src,
      client->DefineBuffer(
          std::make_shared<const Shape>(std::move(device_shape)), mem0,
          /*raw_buffer=*/PjRtRawBufferRef(), {std::move(error_event)}));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource null_src,
                       CreateCopySource(*null_raw_src));
  ASSERT_OK_AND_ASSIGN((auto [null_dst_buf, null_dst]),
                       client->CreateCopyDestination(shape, mem1, &ascending));
  std::move(null_src).CopyTo(std::move(null_dst));
  error_promise.Set(absl::DataLossError("null raw source"));
  EXPECT_THAT(null_dst_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kDataLoss,
                       ::testing::HasSubstr("null raw source")));
}

TEST(PjRtTwoPhaseCopyTest, IncompatibleDestination) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client0,
                       MakeMultiDeviceCpuClient(2));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client1,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const c0_mem0,
      client0->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const c0_mem1,
      client0->addressable_devices()[1]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const c1_mem0,
      client1->addressable_devices()[0]->default_memory_space());

  const Literal literal = LiteralUtil::CreateR2<int32_t>({{1, 2}, {3, 4}});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buf,
                       client0->BufferFromHostLiteral(literal, c0_mem0));

  const Layout ascending = LayoutUtil::MakeLayout({0, 1});
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource layout_mismatch_src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN(
      (auto [layout_mismatch_buf, layout_mismatch_dst]),
      client0->CreateCopyDestination(literal.shape(), c0_mem1, &ascending));
  std::move(layout_mismatch_src).CopyTo(std::move(layout_mismatch_dst));
  EXPECT_THAT(layout_mismatch_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       ::testing::HasSubstr("matching on-device shapes")));

  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource cross_client_src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN((auto [cross_client_buf, cross_client_dst]),
                       client1->CreateCopyDestination(literal.shape(), c1_mem0,
                                                      /*layout=*/nullptr));
  std::move(cross_client_src).CopyTo(std::move(cross_client_dst));
  EXPECT_THAT(cross_client_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       ::testing::HasSubstr("same CommonPjRtClient")));

  // `src_buf` remains donatable after rejected copies.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> overwrite,
                       client0->BufferFromHostLiteral(literal, c0_mem0));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> reused,
      overwrite->CopyToMemorySpace(/*donated_dst=*/src_buf.get()));
  EXPECT_THAT(reused->GetReadyFuture().Await(), IsOk());
}

TEST(PjRtTwoPhaseCopyTest, TokenAndZeroElementShapes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(2));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem1,
      client->addressable_devices()[1]->default_memory_space());

  for (const Literal& literal :
       {LiteralUtil::CreateToken(),
        LiteralUtil::CreateFromDimensions(S32, {0, 4})}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buf,
                         client->BufferFromHostLiteral(literal, mem0));
    ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src,
                         CreateCopySource(*src_buf));
    ASSERT_OK_AND_ASSIGN((auto [dst_buf, dst]),
                         client->CreateCopyDestination(literal.shape(), mem1,
                                                       /*layout=*/nullptr));
    std::move(src).CopyTo(std::move(dst));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                         dst_buf->ToLiteral().Await());
    EXPECT_EQ(*out, literal);
  }
}

TEST(PjRtTwoPhaseCopyTest, DonatedDestination) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(2));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem1,
      client->addressable_devices()[1]->default_memory_space());

  const Layout ascending = LayoutUtil::MakeLayout({0, 1});
  const Literal old_lit = LiteralUtil::CreateR2<int32_t>({{1, 2}, {3, 4}});
  const Literal new_lit = LiteralUtil::CreateR2<int32_t>({{10, 20}, {30, 40}});

  // Reuses backing memory and layout, waiting for `prior_read` before writing.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buf,
      client->BufferFromHostLiteral(new_lit, mem0, &ascending));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> donated_buf,
      client->BufferFromHostLiteral(old_lit, mem1, &ascending));
  ASSERT_OK_AND_ASSIGN(void* const donated_ptr,
                       GetOpaqueDevicePointer(*donated_buf));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource prior_read,
                       CreateCopySource(*donated_buf));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN((auto [dst_buf, dst]),
                       client->CreateCopyDestination(donated_buf.get()));
  EXPECT_TRUE(donated_buf->IsDeleted());
  std::move(src).CopyTo(std::move(dst));
  EXPECT_FALSE(dst_buf->GetReadyFuture().IsReady());

  ASSERT_OK_AND_ASSIGN(
      (auto [reader_buf, reader_dst]),
      client->CreateCopyDestination(old_lit.shape(), mem0, &ascending));
  std::move(prior_read).CopyTo(std::move(reader_dst));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> reader_out,
                       reader_buf->ToLiteral().Await());
  EXPECT_EQ(*reader_out, old_lit);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dst_out,
                       dst_buf->ToLiteral().Await());
  EXPECT_EQ(*dst_out, new_lit);
  EXPECT_EQ(dst_buf->on_device_shape().layout(), ascending);
  ASSERT_OK_AND_ASSIGN(void* const dst_ptr, GetOpaqueDevicePointer(*dst_buf));
  EXPECT_EQ(dst_ptr, donated_ptr);

  // `SetError` fails immediately while deferring raw-buffer release until the
  // donated buffer's pending dependency completes.
  auto [dep_promise, dep_future] = MakePromise<>();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dep_buf,
      dst_buf->DonateWithControlDependency(std::move(dep_future)));
  ASSERT_OK_AND_ASSIGN((auto [cancelled_buf, cancelled_dst]),
                       client->CreateCopyDestination(dep_buf.get()));
  std::move(cancelled_dst).SetError(absl::AbortedError("cancel donated"));
  EXPECT_THAT(cancelled_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kAborted));
  cancelled_buf.reset();
  dep_promise.Set();

  // An error on a donated destination propagates to the output without
  // failing reads of the source buffer.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> err_donated,
      client->CreateErrorBuffer(absl::DataLossError("bad donated"),
                                new_lit.shape(), mem1, &ascending));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src_for_err,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN((auto [err_dst_buf, err_dst]),
                       client->CreateCopyDestination(err_donated.get()));
  std::move(src_for_err).CopyTo(std::move(err_dst));
  EXPECT_THAT(err_dst_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kDataLoss,
                       ::testing::HasSubstr("bad donated")));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> src_out,
                       src_buf->ToLiteral().Await());
  EXPECT_EQ(*src_out, new_lit);
}

TEST(PjRtTwoPhaseCopyTest, SelfDonatedDestination) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());

  const Literal literal = LiteralUtil::CreateR1<int32_t>({10, 20, 30});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buf,
                       client->BufferFromHostLiteral(literal, mem0));
  ASSERT_OK_AND_ASSIGN(void* const ptr, GetOpaqueDevicePointer(*buf));

  // Self-donation skips `self_src`'s own usage event while still waiting on
  // `other_read`.
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource self_src,
                       CreateCopySource(*buf));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource other_read_val,
                       CreateCopySource(*buf));
  std::optional<CommonPjRtClient::CopySource> other_read(
      std::move(other_read_val));
  ASSERT_OK_AND_ASSIGN((auto [self_buf, self_dst]),
                       client->CreateCopyDestination(buf.get()));
  std::move(self_src).CopyTo(std::move(self_dst));
  EXPECT_FALSE(self_buf->GetReadyFuture().IsReady());

  other_read.reset();
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> self_out,
                       self_buf->ToLiteral().Await());
  EXPECT_EQ(*self_out, literal);
  ASSERT_OK_AND_ASSIGN(void* const self_ptr, GetOpaqueDevicePointer(*self_buf));
  EXPECT_EQ(self_ptr, ptr);
}

TEST(PjRtTwoPhaseCopyTest, InvalidDonatedDestination) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> other_client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const other_mem,
      other_client->addressable_devices()[0]->default_memory_space());

  const Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2});

  // Deleted buffer.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> deleted_buf,
                       client->BufferFromHostLiteral(literal, mem0));
  deleted_buf->Delete();
  EXPECT_THAT(client->CreateCopyDestination(deleted_buf.get()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Buffer on a different client.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> foreign_buf,
                       other_client->BufferFromHostLiteral(literal, other_mem));
  EXPECT_THAT(client->CreateCopyDestination(foreign_buf.get()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(foreign_buf->IsDeleted());

  // Buffer with an active external reference.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> pinned_buf,
                       client->BufferFromHostLiteral(literal, mem0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> ext_ref,
                       pinned_buf->AcquireExternalReference());
  EXPECT_THAT(client->CreateCopyDestination(pinned_buf.get()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(pinned_buf->IsDeleted());
  ext_ref.reset();

  // Buffer with no backing raw buffer.
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef err_event,
      client->CreateDeviceEvent(
          mem0, Future<>(absl::DataLossError("no raw buffer"))));
  ASSERT_OK_AND_ASSIGN(
      Shape device_shape,
      client->MakeDefaultShapeForMemorySpace(mem0, literal.shape(),
                                             /*layout=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> null_raw_buf,
      client->DefineBuffer(
          std::make_shared<const Shape>(std::move(device_shape)), mem0,
          /*raw_buffer=*/PjRtRawBufferRef(), {std::move(err_event)}));
  EXPECT_THAT(client->CreateCopyDestination(null_raw_buf.get()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(null_raw_buf->IsDeleted());
}

}  // namespace
}  // namespace xla
