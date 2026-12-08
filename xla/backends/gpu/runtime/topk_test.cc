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

#include "xla/backends/gpu/runtime/topk.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <tuple>
#include <vector>

#include "absl/random/random.h"
#include "absl/strings/ascii.h"
#include "absl/strings/substitute.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/kernel_serialization_check.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu::kernel::topk {

using ::testing::Combine;
using ::testing::Values;

template <typename T>
std::vector<T> RandomVecRange(int num_elements, T start, T end) {
  std::vector<T> local;
  local.reserve(num_elements);
  thread_local absl::BitGen gen;
  for (int i = 0; i < num_elements; ++i) {
    local.push_back(absl::Uniform<T>(gen, start, end));
  }
  return local;
}

template <typename T>
std::vector<T> RandomVec(int num_elements) {
  return RandomVecRange(num_elements, static_cast<T>(0),
                        static_cast<T>(num_elements));
}

template <typename T>
std::vector<T> RandomVecNegative(int num_elements) {
  return RandomVecRange(num_elements, -static_cast<T>(num_elements),
                        static_cast<T>(0));
}

PrimitiveType Get(float) { return PrimitiveType::F32; }

PrimitiveType Get(bfloat16) { return PrimitiveType::BF16; }

// Params:
//  - n_kb: number of elements in kilobytes.
//  - k: number of elements to return.
//  - batch_size
//  - offset
using TopKKernelTest =
    ::testing::TestWithParam<std::tuple<int, int, int, int, Order>>;

// In this test we only check that the TopK logic works with float. For the full
// dtype coverage suite, please add them to topk_test.cc, where we can use XLA
// utilities to simplify the test logic.
TEST_P(TopKKernelTest, TopKFloat) {
  using T = float;

  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  // TODO(intel-tf): Remove this check once specialization for SYCL/oneAPI
  // backend is added.
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();
  se::StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  auto stream = executor->CreateStream().value();

  const auto [n_kb, k, batch_size, offset, order] = GetParam();
  const size_t n = n_kb * 1024 + offset;

  se::DeviceAddress<T> input_buffer =
      executor->AllocateArray<T>(n * batch_size, 0);
  se::DeviceAddress<T> output_values =
      executor->AllocateArray<T>(k * batch_size, 0);
  se::DeviceAddress<uint32_t> output_indices =
      executor->AllocateArray<uint32_t>(k * batch_size, 0);

  auto source = RandomVec<T>(n * batch_size);
  ASSERT_OK(
      stream->Memcpy(&input_buffer, source.data(), n * batch_size * sizeof(T)));
  ASSERT_OK(stream->MemZero(&output_values, k * batch_size * sizeof(T)));
  ASSERT_OK(
      stream->MemZero(&output_indices, k * batch_size * sizeof(uint32_t)));

  ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  ASSERT_OK_AND_ASSIGN(
      auto custom_kernel,
      GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                    platform->Name(), desc->threads_per_warp(), order));

  ASSERT_OK_AND_ASSIGN(auto kernel,
                       executor->LoadKernel(custom_kernel.kernel_spec()));

  // Launch topk kernel with device memory arguments.
  stream_executor::KernelArgsDeviceAddressArray arr(
      std::vector<se::DeviceAddressBase>(
          {input_buffer, output_values, output_indices}),
      custom_kernel.shared_memory_bytes());
  ASSERT_OK(kernel->Launch(custom_kernel.thread_dims(),
                           custom_kernel.block_dims(), stream.get(), arr));

  std::vector<T> got(k);
  ASSERT_TRUE(stream->BlockHostUntilDone().ok());
  for (int i = 0; i < batch_size; i++) {
    ASSERT_OK(stream->Memcpy(got.data(), output_values.GetSlice(k * i, k),
                             k * sizeof(T)));
    std::vector<T> slice(source.data() + n * i, source.data() + n * (i + 1));
    std::sort(slice.begin(), slice.end(), std::greater<T>());
    slice.resize(k);
    EXPECT_THAT(got, ::testing::ElementsAreArray(slice))
        << " k=" << k << ", batch_size=" << batch_size << " i=" << i;
  }
  executor->Deallocate(&input_buffer);
  executor->Deallocate(&output_values);
  executor->Deallocate(&output_indices);
}

TEST_P(TopKKernelTest, TopKPackedNegative) {
  using T = float;

  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  // TODO(intel-tf): Remove this check once specialization for SYCL/oneAPI
  // backend is added.
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();
  se::StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  auto stream = executor->CreateStream().value();

  const auto [n_kb, k, batch_size, offset, order] = GetParam();
  const size_t n = n_kb * 1024 + offset;

  se::DeviceAddress<T> input_buffer =
      executor->AllocateArray<T>(n * batch_size, 0);
  se::DeviceAddress<T> output_values =
      executor->AllocateArray<T>(k * batch_size, 0);
  se::DeviceAddress<uint32_t> output_indices =
      executor->AllocateArray<uint32_t>(k * batch_size, 0);

  auto source = RandomVecNegative<T>(n * batch_size);
  ASSERT_OK(
      stream->Memcpy(&input_buffer, source.data(), n * batch_size * sizeof(T)));
  ASSERT_OK(stream->MemZero(&output_values, k * batch_size * sizeof(T)));
  ASSERT_OK(
      stream->MemZero(&output_indices, k * batch_size * sizeof(uint32_t)));

  ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  ASSERT_OK_AND_ASSIGN(
      auto custom_kernel,
      GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                    platform->Name(), desc->threads_per_warp(), order));

  ASSERT_OK_AND_ASSIGN(auto kernel,
                       executor->LoadKernel(custom_kernel.kernel_spec()));

  // Launch topk kernel with device memory arguments.
  stream_executor::KernelArgsDeviceAddressArray arr(
      std::vector<se::DeviceAddressBase>(
          {input_buffer, output_values, output_indices}),
      custom_kernel.shared_memory_bytes());
  ASSERT_OK(kernel->Launch(custom_kernel.thread_dims(),
                           custom_kernel.block_dims(), stream.get(), arr));

  std::vector<T> got(k);
  ASSERT_TRUE(stream->BlockHostUntilDone().ok());
  for (int i = 0; i < batch_size; i++) {
    ASSERT_OK(stream->Memcpy(got.data(), output_values.GetSlice(k * i, k),
                             k * sizeof(T)));
    std::vector<T> slice(source.data() + n * i, source.data() + n * (i + 1));
    std::sort(slice.begin(), slice.end(), std::greater<T>());
    slice.resize(k);
    EXPECT_THAT(got, ::testing::ElementsAreArray(slice))
        << " k=" << k << ", batch_size=" << batch_size << " i=" << i;
  }
  executor->Deallocate(&input_buffer);
  executor->Deallocate(&output_values);
  executor->Deallocate(&output_indices);
}

TEST_P(TopKKernelTest, EnsureSerializable) {
  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  // TODO(intel-tf): Remove this check once specialization for SYCL/oneAPI
  // backend is added.
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();

  const auto [n_kb, k, batch_size, offset, order] = GetParam();
  const size_t n = n_kb * 1024 + offset;

  ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  auto custom_kernel =
      GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                    platform->Name(), desc->threads_per_warp(), order);

  stream_executor::gpu::VerifyKernelIsSerializable(custom_kernel->kernel_spec(),
                                                   platform->id());
}

INSTANTIATE_TEST_SUITE_P(TopKTests, TopKKernelTest,
                         Combine(
                             /*n_kb=*/Values(1, 8, 12, 64, 128),
                             /*k=*/Values(1, 2, 8, 16, 7, 12),
                             /*batch_size=*/Values(1, 16, 64, 128),
                             /*offset=*/Values(0, 7, 4),
                             /*order=*/Values(Order::kTotal, Order::kPartial)),
                         [](const auto& info) {
                           return absl::Substitute(
                               "n$0KiB_k$1_batch_size$2_offset$3_order$4",
                               std::get<0>(info.param), std::get<1>(info.param),
                               std::get<2>(info.param), std::get<3>(info.param),
                               std::get<4>(info.param) == Order::kTotal
                                   ? "Total"
                                   : "Partial");
                         });

TEST(TopKKernelZeroOneTest, ExhaustiveZeroOneAndEdgeCases) {
  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();
  se::StreamExecutor* executor = platform->ExecutorForDevice(0).value();
  auto stream = executor->CreateStream().value();
  ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  const size_t warp_size = desc->threads_per_warp();

  auto run_topk = [&](const std::vector<float>& source, size_t n, size_t k,
                      size_t batch_size, std::vector<float>& got_vals,
                      std::vector<uint32_t>& got_idxs) {
    auto in_buf = executor->AllocateArray<float>(n * batch_size, 0);
    auto val_buf = executor->AllocateArray<float>(k * batch_size, 0);
    auto idx_buf = executor->AllocateArray<uint32_t>(k * batch_size, 0);
    ASSERT_OK(
        stream->Memcpy(&in_buf, source.data(), n * batch_size * sizeof(float)));
    ASSERT_OK_AND_ASSIGN(
        auto custom_kernel,
        GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                      platform->Name(), warp_size, Order::kTotal));
    ASSERT_OK_AND_ASSIGN(auto kernel,
                         executor->LoadKernel(custom_kernel.kernel_spec()));
    stream_executor::KernelArgsDeviceAddressArray arr(
        std::vector<se::DeviceAddressBase>({in_buf, val_buf, idx_buf}),
        custom_kernel.shared_memory_bytes());
    ASSERT_OK(kernel->Launch(custom_kernel.thread_dims(),
                             custom_kernel.block_dims(), stream.get(), arr));
    got_vals.resize(k * batch_size);
    got_idxs.resize(k * batch_size);
    ASSERT_OK(stream->Memcpy(got_vals.data(), val_buf,
                             k * batch_size * sizeof(float)));
    ASSERT_OK(stream->Memcpy(got_idxs.data(), idx_buf,
                             k * batch_size * sizeof(uint32_t)));
    ASSERT_TRUE(stream->BlockHostUntilDone().ok());
    executor->Deallocate(&in_buf);
    executor->Deallocate(&val_buf);
    executor->Deallocate(&idx_buf);
  };

  // Exhaustive zero-one verification for K in {4, 8, 16} (all 2^K inputs).
  for (size_t k : {size_t{4}, size_t{8}, size_t{16}}) {
    const size_t batch_size = size_t{1} << k;
    const size_t n = warp_size * k;
    std::vector<float> source(batch_size * n, -1.0f);
    for (size_t mask = 0; mask < batch_size; ++mask) {
      for (size_t i = 0; i < k; ++i) {
        source[mask * n + warp_size * i] = ((mask >> i) & 1u) ? 1.0f : 0.0f;
      }
    }
    std::vector<float> got_vals;
    std::vector<uint32_t> got_idxs;
    run_topk(source, n, k, batch_size, got_vals, got_idxs);
    for (size_t mask = 0; mask < batch_size; ++mask) {
      size_t pos = 0;
      for (int bit = 1; bit >= 0; --bit) {
        for (size_t i = 0; i < k; ++i) {
          if (static_cast<int>((mask >> i) & 1u) == bit) {
            ASSERT_EQ(got_vals[mask * k + pos], static_cast<float>(bit))
                << "k=" << k << " mask=" << mask << " pos=" << pos;
            ASSERT_EQ(got_idxs[mask * k + pos],
                      static_cast<uint32_t>(warp_size * i))
                << "k=" << k << " mask=" << mask << " pos=" << pos;
            ++pos;
          }
        }
      }
    }
  }

  // Partial k < K, multi-lane bitonic Reduce, and +/-NaN, +/-inf, -0/+0, ties.
  auto to_ordered = [](float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  };
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<float> specials = {-qnan, -inf, -1.0f, -0.0f, +0.0f,
                                       +0.0f, 1.0f, 1.0f,  inf,   qnan};
  const size_t n = warp_size * 16;
  std::vector<float> edge_in(n, -2.0f);
  for (size_t i = 0; i < specials.size(); ++i) {
    edge_in[i * warp_size] = specials[i];
    edge_in[i * warp_size + 1] = specials[specials.size() - 1 - i];
    edge_in[i * warp_size + warp_size - 1] =
        specials[(i * 3) % specials.size()];
  }
  std::vector<uint32_t> ref_order(n);
  for (uint32_t i = 0; i < n; ++i) ref_order[i] = i;
  std::sort(ref_order.begin(), ref_order.end(), [&](uint32_t a, uint32_t b) {
    uint32_t oa = to_ordered(edge_in[a]);
    uint32_t ob = to_ordered(edge_in[b]);
    return oa == ob ? a < b : oa > ob;
  });
  for (size_t k : {size_t{3}, size_t{7}, size_t{12}, size_t{16}}) {
    std::vector<float> got_vals;
    std::vector<uint32_t> got_idxs;
    run_topk(edge_in, n, k, /*batch_size=*/1, got_vals, got_idxs);
    for (size_t i = 0; i < k; ++i) {
      EXPECT_EQ(to_ordered(got_vals[i]), to_ordered(edge_in[ref_order[i]]))
          << "k=" << k << " i=" << i;
      EXPECT_EQ(got_idxs[i], ref_order[i]) << "k=" << k << " i=" << i;
    }
  }
}

}  // namespace xla::gpu::kernel::topk
