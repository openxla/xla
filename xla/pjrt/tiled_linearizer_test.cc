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

#include "xla/pjrt/tiled_linearizer.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/transpose.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

constexpr int64_t kTargetChunkBytes = 2LL << 20;  // 2 MiB
// Matches TPU v5e/v4 DMA granule (v5p/v6e/v7x require 32 B).
constexpr int64_t kDmaAlignment = 512;

Shape MakeTiledShape(PrimitiveType type, absl::Span<const int64_t> dims,
                     absl::Span<const int64_t> minor_to_major,
                     absl::Span<const Tile> tiles,
                     int64_t element_size_in_bits = 0) {
  Shape s = ShapeUtil::MakeShapeWithDenseLayout(type, dims, minor_to_major);
  s.mutable_layout()->mutable_tiles()->assign(tiles.begin(), tiles.end());
  s.mutable_layout()->set_element_size_in_bits(element_size_in_bits);
  return s;
}

void VerifyChunkedH2DAndD2H(const Shape& host_shape, const Shape& device_shape,
                            int64_t offset_alignment = kDmaAlignment,
                            int64_t size_alignment = kDmaAlignment) {
  ASSERT_OK_AND_ASSIGN(Literal src, MakeFakeLiteral(host_shape));
  const int64_t dev_bytes = ShapeUtil::ArraySize(device_shape);

  std::shared_ptr<TransposePlan> h2d_plan =
      TiledLinearizer::CreateChunkedTransposePlan(
          /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
          device_shape, kTargetChunkBytes, offset_alignment, size_alignment);
  ASSERT_NE(h2d_plan, nullptr) << device_shape.ToString(true);
  ASSERT_GT(h2d_plan->Parallelism(), 1);
  EXPECT_EQ(h2d_plan->OutputChunkOffsetBytes(h2d_plan->Parallelism() - 1) +
                h2d_plan->OutputChunkSizeBytes(h2d_plan->Parallelism() - 1),
            dev_bytes);

  // Reference linearized buffer via
  // TiledLinearizer::LinearizeUsingTransposeInto.
  struct alignas(64) Aligned64 {
    uint8_t bytes[64];
  };
  std::vector<Aligned64> expected_storage((dev_bytes + 63) / 64);
  absl::Span<uint8_t> expected(expected_storage[0].bytes, dev_bytes);
  absl::c_fill(expected, 0xCD);
  std::vector<int64_t> host_strides(host_shape.dimensions().size());
  ASSERT_OK(
      ShapeUtil::UnpackedByteStrides(host_shape, absl::MakeSpan(host_strides)));
  ASSERT_OK(TiledLinearizer::LinearizeUsingTransposeInto(
      expected, src.untyped_data(), host_shape, host_strides,
      device_shape.layout(), /*set_padding_to_nan=*/false,
      /*dynamic_sizes=*/{}, TiledLinearizer::ParallelismOptions{}));

  // Chunked H2D output executed in parallel across chunks.
  std::vector<uint8_t> actual(dev_bytes, 0xAB);
  {
    const int n = h2d_plan->Parallelism();
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "h2d_chunks", 4);
    for (int c = 0; c < n; ++c) {
      pool.Schedule([&, c]() {
        h2d_plan->ExecuteChunk(
            c, src.untyped_data(),
            actual.data() + h2d_plan->OutputChunkOffsetBytes(c),
            /*input_is_global=*/true,
            /*output_is_global=*/false);
      });
    }
  }
  EXPECT_EQ(absl::MakeConstSpan(actual), absl::MakeConstSpan(expected))
      << device_shape.ToString(true);

  // Chunked D2H roundtrip executed in parallel across chunks.
  std::shared_ptr<TransposePlan> d2h_plan =
      TiledLinearizer::CreateChunkedTransposePlan(
          /*is_h2d=*/false, host_shape, /*host_byte_strides=*/std::nullopt,
          device_shape, kTargetChunkBytes, offset_alignment, size_alignment);
  ASSERT_NE(d2h_plan, nullptr) << device_shape.ToString(true);
  ASSERT_GT(d2h_plan->Parallelism(), 1);
  EXPECT_EQ(d2h_plan->InputChunkOffsetBytes(d2h_plan->Parallelism() - 1) +
                d2h_plan->InputChunkSizeBytes(d2h_plan->Parallelism() - 1),
            dev_bytes);

  ASSERT_OK_AND_ASSIGN(Literal roundtrip, Literal::Make(host_shape));
  {
    const int n = d2h_plan->Parallelism();
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "d2h_chunks", 4);
    for (int c = 0; c < n; ++c) {
      pool.Schedule([&, c]() {
        d2h_plan->ExecuteChunk(
            c, actual.data() + d2h_plan->InputChunkOffsetBytes(c),
            roundtrip.untyped_data(), /*input_is_global=*/false,
            /*output_is_global=*/true);
      });
    }
  }
  EXPECT_TRUE(LiteralTestUtil::Equal(src, roundtrip))
      << device_shape.ToString(true);
}

TEST(TiledLinearizerTest, CreateChunkedTransposePlan1DUnpackedAndPacked) {
  // 1D 32-bit with exact and partial T(1024) tiles.
  for (int64_t len : {int64_t{1024 * 1536}, int64_t{1024 * 1536 + 17}}) {
    Shape host = ShapeUtil::MakeShape(F32, {len});
    Shape dev = MakeTiledShape(F32, {len}, {0}, {Tile({1024})});
    SCOPED_TRACE(dev.ToString(true));
    VerifyChunkedH2DAndD2H(host, dev);
  }

  // 1D sub-32-bit packed 3-level layouts: F16/BF16 (2x), U8/S8 (4x), S4 (8x),
  // including partial outer T(1024) tiles whose length is divisible by 128.
  struct Packed1DCase {
    PrimitiveType type;
    int64_t len;
    int64_t outer_tile;
    int64_t packing_factor;
    int64_t elem_bits;
  };
  static constexpr Packed1DCase kCases[] = {
      {F16, 1024 * 3072, 1024, 2, 0},
      {BF16, 1024 * 3072 + 128 * 3, 1024, 2, 0},
      {U8, 1024 * 6144, 1024, 4, 0},
      {S8, 1024 * 6144 + 128 * 5, 1024, 4, 0},
      {S4, 1024 * 12288 + 128 * 7, 1024, 8, 4},
      {U2, 2048 * 12288 + 128 * 9, 2048, 16, 2},
  };
  for (const Packed1DCase& tc : kCases) {
    Shape host = ShapeUtil::MakeShape(tc.type, {tc.len});
    Shape dev = MakeTiledShape(
        tc.type, {tc.len}, {0},
        {Tile({tc.outer_tile}), Tile({128}), Tile({tc.packing_factor, 1})},
        tc.elem_bits);
    SCOPED_TRACE(dev.ToString(true));
    VerifyChunkedH2DAndD2H(host, dev);
  }
}

TEST(TiledLinearizerTest, CreateChunkedTransposePlan1DStridedH2D) {
  // Custom host strides (stride-2 slice) for 1D packed F16 and 1D S64.
  {
    constexpr int64_t kLen = 1024 * 3072;
    Shape host = ShapeUtil::MakeShape(F16, {kLen});
    Shape dev = MakeTiledShape(F16, {kLen}, {0},
                               {Tile({1024}), Tile({128}), Tile({2, 1})});
    std::vector<uint16_t> strided_buf(kLen * 2);
    std::vector<uint16_t> dense_buf(kLen);
    for (int64_t i = 0; i < kLen; ++i) {
      uint16_t v = static_cast<uint16_t>((i * 13 + 7) & 0xffff);
      strided_buf[i * 2] = v;
      strided_buf[i * 2 + 1] = 0xdead;
      dense_buf[i] = v;
    }
    const int64_t strides[1] = {4};
    std::shared_ptr<TransposePlan> strided_plan =
        TiledLinearizer::CreateChunkedTransposePlan(
            /*is_h2d=*/true, host, absl::MakeConstSpan(strides), dev,
            kTargetChunkBytes, kDmaAlignment, kDmaAlignment);
    std::shared_ptr<TransposePlan> dense_plan =
        TiledLinearizer::CreateChunkedTransposePlan(
            /*is_h2d=*/true, host, /*host_byte_strides=*/std::nullopt, dev,
            kTargetChunkBytes, kDmaAlignment, kDmaAlignment);
    ASSERT_NE(strided_plan, nullptr);
    ASSERT_NE(dense_plan, nullptr);

    const int64_t dev_bytes = ShapeUtil::ArraySize(dev);
    std::vector<uint8_t> out_strided(dev_bytes, 0xaa);
    std::vector<uint8_t> out_dense(dev_bytes, 0xbb);
    for (int c = 0; c < strided_plan->Parallelism(); ++c) {
      strided_plan->ExecuteChunk(
          c, strided_buf.data(),
          out_strided.data() + strided_plan->OutputChunkOffsetBytes(c),
          /*input_is_global=*/true, /*output_is_global=*/false);
    }
    for (int c = 0; c < dense_plan->Parallelism(); ++c) {
      dense_plan->ExecuteChunk(
          c, dense_buf.data(),
          out_dense.data() + dense_plan->OutputChunkOffsetBytes(c),
          /*input_is_global=*/true, /*output_is_global=*/false);
    }
    EXPECT_EQ(out_strided, out_dense);
  }
  {
    constexpr int64_t kLen = 1024 * 768 + 19;
    Shape host = ShapeUtil::MakeShape(S64, {kLen});
    Shape dev = MakeTiledShape(S64, {kLen}, {0}, {Tile({1024})});
    std::vector<int64_t> strided_buf(kLen * 2);
    std::vector<int64_t> dense_buf(kLen);
    for (int64_t i = 0; i < kLen; ++i) {
      int64_t v = (i * 0x0100000003LL) ^ 0x55AA123400FFLL;
      strided_buf[i * 2] = v;
      strided_buf[i * 2 + 1] = -1;
      dense_buf[i] = v;
    }
    const int64_t strides[1] = {16};
    std::shared_ptr<TransposePlan> strided_plan =
        TiledLinearizer::CreateChunkedTransposePlan(
            /*is_h2d=*/true, host, absl::MakeConstSpan(strides), dev,
            kTargetChunkBytes, kDmaAlignment, kDmaAlignment);
    std::shared_ptr<TransposePlan> dense_plan =
        TiledLinearizer::CreateChunkedTransposePlan(
            /*is_h2d=*/true, host, /*host_byte_strides=*/std::nullopt, dev,
            kTargetChunkBytes, kDmaAlignment, kDmaAlignment);
    ASSERT_NE(strided_plan, nullptr);
    ASSERT_NE(dense_plan, nullptr);

    const int64_t dev_bytes = ShapeUtil::ArraySize(dev);
    std::vector<uint8_t> out_strided(dev_bytes, 0xaa);
    std::vector<uint8_t> out_dense(dev_bytes, 0xbb);
    for (int c = 0; c < strided_plan->Parallelism(); ++c) {
      strided_plan->ExecuteChunk(
          c, strided_buf.data(),
          out_strided.data() + strided_plan->OutputChunkOffsetBytes(c),
          /*input_is_global=*/true, /*output_is_global=*/false);
    }
    for (int c = 0; c < dense_plan->Parallelism(); ++c) {
      dense_plan->ExecuteChunk(
          c, dense_buf.data(),
          out_dense.data() + dense_plan->OutputChunkOffsetBytes(c),
          /*input_is_global=*/true, /*output_is_global=*/false);
    }
    EXPECT_EQ(out_strided, out_dense);
  }
}

TEST(TiledLinearizerTest, CreateChunkedTransposePlan64Bit1DAndND) {
  // 1D 64-bit types (S64, U64, C64) with exact and partial T(1024) tiles.
  for (PrimitiveType type : {S64, U64, C64}) {
    for (int64_t len : {int64_t{1024 * 768}, int64_t{1024 * 768 + 19}}) {
      Shape host = ShapeUtil::MakeShape(type, {len});
      Shape dev = MakeTiledShape(type, {len}, {0}, {Tile({1024})});
      SCOPED_TRACE(dev.ToString(true));
      VerifyChunkedH2DAndD2H(host, dev);
    }
  }

  // 2D and 3D 64-bit layouts (default, transposed, partial tiles).
  struct Case64 {
    PrimitiveType type;
    std::vector<int64_t> dims;
    std::vector<int64_t> host_m2m;
    std::vector<int64_t> dev_m2m;
  };
  const std::vector<Case64> cases = {
      {S64, {512, 1536}, {1, 0}, {1, 0}},
      {S64, {515, 1537}, {1, 0}, {1, 0}},
      {U64, {512, 1536}, {1, 0}, {0, 1}},
      {C64, {512, 1536}, {0, 1}, {1, 0}},
      {S64, {4, 130, 1537}, {2, 1, 0}, {1, 2, 0}},
  };
  for (const Case64& tc : cases) {
    Shape host =
        ShapeUtil::MakeShapeWithDenseLayout(tc.type, tc.dims, tc.host_m2m);
    Shape dev = MakeTiledShape(tc.type, tc.dims, tc.dev_m2m, {Tile({8, 128})});
    SCOPED_TRACE(dev.ToString(true));
    VerifyChunkedH2DAndD2H(host, dev);
  }
}

TEST(TiledLinearizerTest, CreateChunkedTransposePlanRejectsUnsupportedLayouts) {
  // F64 uses ef57 conversion and must fall back.
  {
    Shape host_1d = ShapeUtil::MakeShape(F64, {1024 * 1024});
    Shape dev_1d = MakeTiledShape(F64, {1024 * 1024}, {0}, {Tile({1024})});
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host_1d, std::nullopt, dev_1d,
                  kTargetChunkBytes, kDmaAlignment, kDmaAlignment),
              nullptr);
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/false, host_1d, std::nullopt, dev_1d,
                  kTargetChunkBytes, kDmaAlignment, kDmaAlignment),
              nullptr);
    Shape host_2d = ShapeUtil::MakeShape(F64, {1024, 1024});
    Shape dev_2d = MakeTiledShape(F64, {1024, 1024}, {1, 0}, {Tile({8, 128})});
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host_2d, std::nullopt, dev_2d,
                  kTargetChunkBytes, kDmaAlignment, kDmaAlignment),
              nullptr);
  }

  // 1D packed layout whose length is not divisible by the lane tile (128).
  {
    Shape host = ShapeUtil::MakeShape(F16, {1024 * 3072 + 17});
    Shape dev = MakeTiledShape(F16, {1024 * 3072 + 17}, {0},
                               {Tile({1024}), Tile({128}), Tile({2, 1})});
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host, std::nullopt, dev, kTargetChunkBytes,
                  kDmaAlignment, kDmaAlignment),
              nullptr);
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/false, host, std::nullopt, dev, kTargetChunkBytes,
                  kDmaAlignment, kDmaAlignment),
              nullptr);
  }

  // 1D shape with 2D tile or mismatched 3-level subtile.
  {
    Shape host = ShapeUtil::MakeShape(F32, {1024 * 1024});
    Shape dev_2d_tile =
        MakeTiledShape(F32, {1024 * 1024}, {0}, {Tile({8, 128})});
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host, std::nullopt, dev_2d_tile,
                  kTargetChunkBytes, kDmaAlignment, kDmaAlignment),
              nullptr);
    Shape host_f16 = ShapeUtil::MakeShape(F16, {1024 * 3072});
    Shape dev_bad_sub = MakeTiledShape(
        F16, {1024 * 3072}, {0}, {Tile({1024}), Tile({128}), Tile({4, 1})});
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host_f16, std::nullopt, dev_bad_sub,
                  kTargetChunkBytes, kDmaAlignment, kDmaAlignment),
              nullptr);
  }

  // 64-bit shape with 2-level subtile or C128.
  {
    Shape host_s64 = ShapeUtil::MakeShape(S64, {512, 1536});
    Shape dev_s64_sub = MakeTiledShape(S64, {512, 1536}, {1, 0},
                                       {Tile({8, 128}), Tile({2, 1})});
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host_s64, std::nullopt, dev_s64_sub,
                  kTargetChunkBytes, kDmaAlignment, kDmaAlignment),
              nullptr);
    Shape host_c128 = ShapeUtil::MakeShape(C128, {512, 512});
    Shape dev_c128 = MakeTiledShape(C128, {512, 512}, {1, 0}, {Tile({8, 128})});
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host_c128, std::nullopt, dev_c128,
                  kTargetChunkBytes, kDmaAlignment, kDmaAlignment),
              nullptr);
  }

  // Unaligned chunk size falls back when caller requires stricter alignment
  // than the tile byte size (3073 * 2048 B is not 4096 B aligned).
  {
    Shape host = ShapeUtil::MakeShape(BF16, {1024 * 3072 + 128 * 3});
    Shape dev = MakeTiledShape(BF16, {1024 * 3072 + 128 * 3}, {0},
                               {Tile({1024}), Tile({128}), Tile({2, 1})});
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host, std::nullopt, dev, kTargetChunkBytes,
                  /*offset_alignment=*/4096, /*size_alignment=*/4096),
              nullptr);
  }
}

}  // namespace
}  // namespace xla
