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
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/synchronization/notification.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.pb.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/proto/proto_matchers.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

using KernelReuseTest = ::testing::Test;

TEST_F(KernelReuseTest, ExportAndLoadWork) {
  KernelReuseCache cache;
  EXPECT_TRUE(cache.IsEmpty());

  const std::string fingerprint = "fingerprint1";

  auto [promise, returned] = tsl::MakePromise<KernelReuseCache::Entry>();
  auto [future, was_cached] =
      cache.GetWithStatus(fingerprint, emitters::KernelArguments{{}},
                          [returned = &returned]() { return *returned; });
  EXPECT_FALSE(was_cached);

  const std::string kernel_name = "kernel_name1";
  EXPECT_FALSE(future.IsReady());
  promise.Set(KernelReuseCache::Entry{kernel_name});

  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& result, future.Await());
  EXPECT_EQ(result.spec.name(), kernel_name);
  EXPECT_FALSE(cache.IsEmpty());

  const CompilationCacheProto proto = cache.Export();
  cache.Clear();

  EXPECT_TRUE(cache.IsEmpty());

  EXPECT_THAT(proto, tsl::proto_testing::EquivToProto(R"pb(
                entries {
                  key: "kernel_name1"
                  value {
                    fingerprint: "fingerprint1"
                    launch_dimensions {
                      block_counts { coordinates { x: 1 y: 1 z: 1 } }
                      thread_counts_per_block { coordinates { x: 1 y: 1 z: 1 } }
                    }
                  }
                }
                compatibility_version: 4
              )pb"));

  EXPECT_OK(cache.Load(proto));
  EXPECT_FALSE(cache.IsEmpty());

  {
    auto [future, was_cached] = cache.GetWithStatus(
        fingerprint, emitters::KernelArguments{{}},
        []() { return absl::UnimplementedError("Should be cached"); });
    EXPECT_TRUE(was_cached);
    ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& result,
                         future.Await());
    EXPECT_EQ(result.spec.name(), kernel_name);
  }
}

TEST_F(KernelReuseTest, ExportAndLoadPreserves3DLaunchAndClusterDims) {
  KernelReuseCache cache;
  const std::string fingerprint = "clustered_fp";
  const std::string kernel_name = "clustered_kernel";

  auto [future, was_cached] =
      cache.GetWithStatus(fingerprint, emitters::KernelArguments{{}}, [&]() {
        return KernelReuseCache::Entry{
            kernel_name,
            LaunchDimensions{se::BlockDim(8, 4, 2), se::ThreadDim(128, 2, 1),
                             se::ClusterDim(2, 2, 1)},
            /*shmem_bytes=*/64};
      });
  EXPECT_FALSE(was_cached);
  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& result, future.Await());
  EXPECT_EQ(result.spec.launch_dimensions().cluster_dims(),
            se::ClusterDim(2, 2, 1));

  const CompilationCacheProto proto = cache.Export();
  EXPECT_THAT(
      proto, tsl::proto_testing::EquivToProto(R"pb(
        entries {
          key: "clustered_kernel"
          value {
            fingerprint: "clustered_fp"
            launch_dimensions {
              block_counts { coordinates { x: 8 y: 4 z: 2 } }
              thread_counts_per_block { coordinates { x: 128 y: 2 z: 1 } }
              cluster_dims { coordinates { x: 2 y: 2 z: 1 } }
            }
            shmem_bytes: 64
          }
        }
        compatibility_version: 4
      )pb"));

  cache.Clear();
  EXPECT_OK(cache.Load(proto));

  auto [reloaded_future, reloaded_cached] = cache.GetWithStatus(
      fingerprint, emitters::KernelArguments{{}},
      []() { return absl::UnimplementedError("Should be cached"); });
  EXPECT_TRUE(reloaded_cached);
  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& reloaded,
                       reloaded_future.Await());
  EXPECT_EQ(reloaded.spec.launch_dimensions(),
            LaunchDimensions(se::BlockDim(8, 4, 2), se::ThreadDim(128, 2, 1),
                             se::ClusterDim(2, 2, 1)));
}

TEST_F(KernelReuseTest, UpdatingDiskKernelCacheWorks) {
  std::string cache_file_path;
  CHECK(tsl::Env::Default()->LocalTempFilename(&cache_file_path));
  {
    const CompilationCacheProto proto = [](std::string kernel_name) {
      KernelReuseCache cache;
      auto [result, was_cached] = cache.GetWithStatus(
          "fingerprint", emitters::KernelArguments{{}}, [&]() {
            KernelReuseCache::Entry entry;
            entry.kernel_name = kernel_name;
            entry.binary = std::make_shared<const std::vector<uint8_t>>(
                std::vector<uint8_t>{5, 6});
            return entry;
          });
      return cache.Export();
    }("k1");
    EXPECT_OK(
        UpdateDiskKernelCache(cache_file_path, /*do_append=*/false, proto));
  }
  {
    const CompilationCacheProto proto = [](std::string kernel_name) {
      KernelReuseCache cache;
      auto [result, was_cached] = cache.GetWithStatus(
          "fingerprint1", emitters::KernelArguments{{}}, [&]() {
            KernelReuseCache::Entry entry;
            entry.kernel_name = kernel_name;
            entry.binary = std::make_shared<const std::vector<uint8_t>>(
                std::vector<uint8_t>{7, 8});
            return entry;
          });
      return cache.Export();
    }("k2");
    EXPECT_OK(
        UpdateDiskKernelCache(cache_file_path, /*do_append=*/true, proto));
  }
  std::string serialized;
  EXPECT_OK(
      tsl::ReadFileToString(tsl::Env::Default(), cache_file_path, &serialized));
  CompilationCacheProto proto;
  EXPECT_TRUE(proto.ParseFromString(serialized));
  EXPECT_EQ(proto.entries_size(), 2);
}

TEST_F(KernelReuseTest, EntryRemainsValidAfterCacheClearAndDestruction) {
  auto [promise, returned] = tsl::MakePromise<KernelReuseCache::Entry>();
  tsl::Future<KernelReuseCache::Kernel> future;
  tsl::Future<KernelReuseCache::Kernel> cached_future;
  {
    KernelReuseCache cache;
    bool was_cached = false;
    std::tie(future, was_cached) =
        cache.GetWithStatus("fingerprint1", emitters::KernelArguments{{}},
                            [returned = std::move(returned)]() mutable {
                              return std::move(returned);
                            });
    EXPECT_FALSE(was_cached);

    std::tie(cached_future, was_cached) = cache.GetWithStatus(
        "fingerprint1", emitters::KernelArguments{{}},
        []() { return absl::UnimplementedError("Should be cached"); });
    EXPECT_TRUE(was_cached);

    cache.Clear();
  }
  {
    auto p = std::move(promise);
    KernelReuseCache::Entry expected;
    expected.kernel_name = "kernel_after_clear";
    expected.binary = std::make_shared<const std::vector<uint8_t>>(
        std::vector<uint8_t>{1, 2, 3});
    p.Set(std::move(expected));
  }

  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& result, future.Await());
  EXPECT_EQ(result.spec.name(), "kernel_after_clear");
  ASSERT_NE(result.binary, nullptr);
  EXPECT_THAT(*result.binary, testing::ElementsAre(1, 2, 3));

  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& cached_result,
                       cached_future.Await());
  EXPECT_EQ(cached_result.binary.get(), result.binary.get());
}

TEST_F(KernelReuseTest, DefaultConstructedEntryHasNonNullEmptyBinary) {
  KernelReuseCache::Entry entry{"empty_kernel"};
  ASSERT_NE(entry.binary, nullptr);
  EXPECT_TRUE(entry.binary->empty());
}

TEST_F(KernelReuseTest, MovingFromReturnedEntryDoesNotMutateCachedEntry) {
  KernelReuseCache cache;
  auto [first_future, first_cached] = cache.GetWithStatus(
      "fp", emitters::KernelArguments{{}},
      []() -> tsl::Future<KernelReuseCache::Entry> {
        KernelReuseCache::Entry entry;
        entry.kernel_name = "shared_kernel";
        entry.binary = std::make_shared<const std::vector<uint8_t>>(
            std::vector<uint8_t>{10, 20, 30});
        return entry;
      });
  EXPECT_FALSE(first_cached);

  // Simulate a consumer (like TritonFusion::Emit) copying Entry into a result
  // struct and then std::move'ing kernel_name and binary out of its copy.
  auto moved_future = first_future.Map([](KernelReuseCache::Kernel entry_copy) {
    std::string moved_name(entry_copy.spec.name());
    std::shared_ptr<const std::vector<uint8_t>> moved_binary =
        std::move(entry_copy.binary);
    return std::make_pair(std::move(moved_name), std::move(moved_binary));
  });
  ASSERT_OK_AND_ASSIGN(auto first_moved, moved_future.Await());
  EXPECT_EQ(first_moved.first, "shared_kernel");
  ASSERT_NE(first_moved.second, nullptr);

  // A subsequent cache hit must still see the intact kernel_name and share the
  // exact same underlying binary buffer.
  auto [second_future, second_cached] = cache.GetWithStatus(
      "fp", emitters::KernelArguments{{}},
      []() { return absl::UnimplementedError("Should be cached"); });
  EXPECT_TRUE(second_cached);
  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& second_result,
                       second_future.Await());
  EXPECT_EQ(second_result.spec.name(), "shared_kernel");
  EXPECT_EQ(second_result.binary.get(), first_moved.second.get());
}

MATCHER_P(HasKernelName, name, "") { return arg.spec.name() == name; }

KernelReuseCache::Entry MakeEntry(std::string name) {
  return KernelReuseCache::Entry{
      .kernel_name = std::move(name),
      .binary = std::make_shared<const std::vector<uint8_t>>(
          std::vector<uint8_t>{1, 2}),
  };
}

template <typename Cache, typename Gen>
std::pair<tsl::Future<KernelReuseCache::Kernel>, bool> GetKernel(Cache& cache,
                                                                 std::string fp,
                                                                 Gen&& gen) {
  return cache.GetWithStatus(std::move(fp), emitters::KernelArguments{{}},
                             std::forward<Gen>(gen));
}

tsl::Future<KernelReuseCache::Entry> UnexpectedCompile() {
  return absl::UnimplementedError("Unexpected compilation");
}

TEST_F(KernelReuseTest, SharedKernelCacheReusesEntriesAndIsolatesPrefixes) {
  SharedKernelCache shared_cache(/*max_entries=*/16);
  KernelCacheView first_view(&shared_cache, "a|b");
  KernelCacheView second_view(&shared_cache, "a|b");
  KernelCacheView other_view(&shared_cache, "a");

  auto [f1, cached1] =
      GetKernel(first_view, "c", []() { return MakeEntry("k1"); });
  EXPECT_FALSE(cached1);
  ASSERT_OK_AND_ASSIGN(KernelReuseCache::Kernel k1, f1.Await());

  auto [f1_repeat, cached1_repeat] =
      GetKernel(first_view, "c", UnexpectedCompile);
  EXPECT_TRUE(cached1_repeat);
  EXPECT_OK(f1_repeat.Await());

  auto [f2, cached2] = GetKernel(second_view, "c", UnexpectedCompile);
  EXPECT_TRUE(cached2);
  ASSERT_OK_AND_ASSIGN(KernelReuseCache::Kernel k2, f2.Await());
  EXPECT_EQ(k2.binary.get(), k1.binary.get());

  // ("a", "b|c") must not collide with ("a|b", "c").
  auto [f_other, cached_other] =
      GetKernel(other_view, "b|c", []() { return MakeEntry("k_other"); });
  EXPECT_FALSE(cached_other);
  EXPECT_THAT(f_other.Await(), IsOkAndHolds(HasKernelName("k_other")));
}

TEST_F(KernelReuseTest, KernelCacheViewForwardsToLocalKernelReuseCache) {
  KernelReuseCache local1;
  KernelReuseCache local2;
  KernelCacheView view1(&local1);
  KernelCacheView view2(&local2);

  auto [f1, cached1] = GetKernel(view1, "fp", []() { return MakeEntry("k1"); });
  EXPECT_FALSE(cached1);
  EXPECT_THAT(f1.Await(), IsOkAndHolds(HasKernelName("k1")));

  auto [f1_repeat, cached1_repeat] = GetKernel(view1, "fp", UnexpectedCompile);
  EXPECT_TRUE(cached1_repeat);
  EXPECT_THAT(f1_repeat.Await(), IsOkAndHolds(HasKernelName("k1")));

  auto [f2, cached2] = GetKernel(view2, "fp", []() { return MakeEntry("k2"); });
  EXPECT_FALSE(cached2);
  EXPECT_THAT(f2.Await(), IsOkAndHolds(HasKernelName("k2")));

  EXPECT_EQ(local1.Export().entries_size(), 1);
}

TEST_F(KernelReuseTest, SharedKernelCacheDeduplicatesConcurrentCallers) {
  SharedKernelCache shared_cache(/*max_entries=*/16);
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "compile", 2);
  auto [promise, generator_future] =
      tsl::MakePromise<KernelReuseCache::Entry>();
  KernelCacheView first_view(&shared_cache, "prefix");
  KernelCacheView second_view(&shared_cache, "prefix");

  absl::Notification compile_started;
  absl::Notification allow_compile_return;
  absl::Notification first_returned;
  std::atomic<int> compile_calls = 0;
  tsl::Future<KernelReuseCache::Kernel> first_future;
  bool first_cached = true;
  pool.Schedule([&]() {
    std::tie(first_future, first_cached) =
        GetKernel(first_view, "fp", [&, future = generator_future]() mutable {
          compile_calls.fetch_add(1, std::memory_order_seq_cst);
          compile_started.Notify();
          allow_compile_return.WaitForNotification();
          return future;
        });
    first_returned.Notify();
  });

  compile_started.WaitForNotification();
  auto [second_future, second_cached] =
      GetKernel(second_view, "fp", UnexpectedCompile);
  allow_compile_return.Notify();
  first_returned.WaitForNotification();
  EXPECT_TRUE(second_cached);
  promise.Set(MakeEntry("k1"));

  ASSERT_OK_AND_ASSIGN(KernelReuseCache::Kernel k1, first_future.Await());
  ASSERT_OK_AND_ASSIGN(KernelReuseCache::Kernel k2, second_future.Await());
  EXPECT_EQ(compile_calls.load(std::memory_order_seq_cst), 1);
  EXPECT_FALSE(first_cached);
  EXPECT_EQ(k2.binary.get(), k1.binary.get());
}

TEST_F(KernelReuseTest, SharedKernelCacheDoesNotCacheErrors) {
  SharedKernelCache shared_cache(/*max_entries=*/2);
  KernelCacheView first_view(&shared_cache, "prefix");
  KernelCacheView second_view(&shared_cache, "prefix");

  ASSERT_OK(GetKernel(first_view, "fp_ok", []() {
              return MakeEntry("k_ok");
            }).first.Await());
  auto [f1, cached1] = GetKernel(first_view, "fp_err", []() {
    return absl::InternalError("ptxas failed");
  });
  EXPECT_FALSE(cached1);
  EXPECT_THAT(f1.Await(), StatusIs(absl::StatusCode::kInternal));

  // Retrying on second_view recovers without evicting fp_ok.
  auto [f_retry, cached_retry] =
      GetKernel(second_view, "fp_err", []() { return MakeEntry("recovered"); });
  EXPECT_FALSE(cached_retry);
  EXPECT_THAT(f_retry.Await(), IsOkAndHolds(HasKernelName("recovered")));

  auto [ok_hit, ok_cached] = GetKernel(second_view, "fp_ok", UnexpectedCompile);
  EXPECT_TRUE(ok_cached);
  EXPECT_THAT(ok_hit.Await(), IsOkAndHolds(HasKernelName("k_ok")));
}

TEST_F(KernelReuseTest,
       SharedKernelCacheRespectsMaxEntriesAndInFlightEviction) {
  auto [p1, f1_gen] = tsl::MakePromise<KernelReuseCache::Entry>();
  tsl::Future<KernelReuseCache::Kernel> stale_future;
  {
    SharedKernelCache shared_cache(/*max_entries=*/1);
    KernelCacheView first_view(&shared_cache, "prefix");
    KernelCacheView second_view(&shared_cache, "prefix");
    stale_future =
        GetKernel(first_view, "fp1", [f1_gen = std::move(f1_gen)]() mutable {
          return std::move(f1_gen);
        }).first;

    // Inserting fp2 clears the full 1-entry cache, evicting in-flight fp1.
    ASSERT_OK(GetKernel(first_view, "fp2", []() {
                return MakeEntry("k2");
              }).first.Await());
    auto [hit_fp2, fp2_cached] =
        GetKernel(second_view, "fp2", UnexpectedCompile);
    EXPECT_TRUE(fp2_cached);
    EXPECT_THAT(hit_fp2.Await(), IsOkAndHolds(HasKernelName("k2")));

    auto [recompiled, was_cached] =
        GetKernel(second_view, "fp1", []() { return MakeEntry("new_gen"); });
    EXPECT_FALSE(was_cached);
    EXPECT_THAT(recompiled.Await(), IsOkAndHolds(HasKernelName("new_gen")));

    p1.Set(MakeEntry("old_gen"));
  }

  EXPECT_THAT(stale_future.Await(), IsOkAndHolds(HasKernelName("old_gen")));
}

}  // namespace
}  // namespace xla::gpu
