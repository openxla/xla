/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/tsl/platform/threadpool.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool_interface.h"

namespace tsl::thread {
namespace {

// ThreadPoolInterface backed by `real_threads` OS threads that reports a
// configurable `reported_num_threads` and per-worker `CurrentThreadId()` values
// (for example all -1 as in fiber pools, duplicates, negative, or out of
// range).
class CustomIdThreadPool final : public tsl::ThreadPoolInterface {
 public:
  CustomIdThreadPool(int reported_num_threads, int real_threads,
                     std::vector<int> worker_tids)
      : reported_num_threads_(reported_num_threads),
        worker_tids_(std::move(worker_tids)) {
    threads_.reserve(real_threads);
    for (int i = 0; i < real_threads; ++i) {
      const int tid =
          worker_tids_.empty() ? -1 : worker_tids_[i % worker_tids_.size()];
      threads_.emplace_back(
          Env::Default()->StartThread(ThreadOptions(), "custom_id_worker",
                                      [this, tid] { WorkerLoop(tid); }));
    }
  }

  ~CustomIdThreadPool() override {
    {
      absl::MutexLock lock(mu_);
      stop_ = true;
      cv_.SignalAll();
    }
    threads_.clear();
  }

  void Schedule(std::function<void()> fn) override {
    absl::MutexLock lock(mu_);
    queue_.push_back(std::move(fn));
    cv_.Signal();
  }

  int NumThreads() const override { return reported_num_threads_; }

  int CurrentThreadId() const override {
    return current_owner_ == this ? current_tid_ : -1;
  }

 private:
  void WorkerLoop(int tid) {
    current_owner_ = this;
    current_tid_ = tid;
    for (;;) {
      std::function<void()> fn;
      {
        absl::MutexLock lock(mu_);
        while (queue_.empty() && !stop_) {
          cv_.Wait(&mu_);
        }
        if (queue_.empty() && stop_) {
          return;
        }
        fn = std::move(queue_.front());
        queue_.pop_front();
      }
      fn();
    }
  }

  static thread_local const CustomIdThreadPool* current_owner_;
  static thread_local int current_tid_;

  const int reported_num_threads_;
  const std::vector<int> worker_tids_;
  absl::Mutex mu_;
  absl::CondVar cv_;
  std::deque<std::function<void()>> queue_;
  bool stop_ = false;
  std::vector<std::unique_ptr<Thread>> threads_;
};

thread_local const CustomIdThreadPool* CustomIdThreadPool::current_owner_ =
    nullptr;
thread_local int CustomIdThreadPool::current_tid_ = -1;

// Runs a DenseBincount-style non-atomic per-worker histogram accumulation and
// verifies strict [0, max_id] bounds, mutual exclusion per worker_id, and exact
// reduced bin counts.
void VerifyExclusiveBincount(ThreadPool& pool, int64_t total,
                             const ThreadPool::SchedulingParams& params) {
  constexpr int kNumBins = 64;
  const int max_id = std::max(pool.NumThreads(), 0);
  const size_t num_slots = static_cast<size_t>(max_id) + 1;
  std::vector<std::vector<int64_t>> partial_bins(
      num_slots, std::vector<int64_t>(kNumBins, 0));
  std::vector<std::atomic<bool>> in_use(num_slots);
  for (auto& flag : in_use) {
    flag.store(false, std::memory_order_relaxed);
  }
  std::atomic<bool> bad_id{false};
  std::atomic<bool> collision{false};

  pool.ParallelForWithWorkerId(
      total, params, [&](int64_t start, int64_t limit, int worker_id) {
        if (worker_id < 0 || worker_id > max_id) {
          bad_id.store(true, std::memory_order_relaxed);
          return;
        }
        const size_t slot = static_cast<size_t>(worker_id);
        if (in_use[slot].exchange(true, std::memory_order_relaxed)) {
          collision.store(true, std::memory_order_relaxed);
        }
        // Intentionally non-atomic read-modify-write, matching DenseBincount's
        // partial_bins(worker_id, value) += 1 contract.
        auto& row = partial_bins[slot];
        for (int64_t i = start; i < limit; ++i) {
          const int bin = static_cast<int>((i * 17 + 5) & (kNumBins - 1));
          row[bin] += 1;
        }
        in_use[slot].store(false, std::memory_order_relaxed);
      });

  EXPECT_FALSE(bad_id.load(std::memory_order_relaxed));
  EXPECT_FALSE(collision.load(std::memory_order_relaxed));

  std::vector<int64_t> expected(kNumBins, 0);
  for (int64_t i = 0; i < total; ++i) {
    expected[static_cast<int>((i * 17 + 5) & (kNumBins - 1))] += 1;
  }
  for (int b = 0; b < kNumBins; ++b) {
    int64_t sum = 0;
    for (size_t s = 0; s < num_slots; ++s) {
      sum += partial_bins[s][b];
    }
    EXPECT_EQ(sum, expected[b]) << "bin=" << b;
  }
}

TEST(ThreadPoolTest, AsExecutor) {
  ThreadPool thread_pool(Env::Default(), "test", 4);
  Executor* executor = thread_pool.AsExecutor();

  absl::Notification notification;
  executor->Execute([&] { notification.Notify(); });
  notification.WaitForNotification();
}

TEST(ThreadPoolTest, FiberPoolAllMinusOneWorkerIdsAreExclusive) {
  // Mirrors fiber-backed pools with NumThreads() == 6 and CurrentThreadId() ==
  // -1 on every worker (b/572843619, b/578079231).
  CustomIdThreadPool fiber_like(/*reported_num_threads=*/6, /*real_threads=*/6,
                                /*worker_tids=*/{-1});
  ThreadPool pool(&fiber_like);

  for (int iter = 0; iter < 8; ++iter) {
    VerifyExclusiveBincount(pool, /*total=*/1024,
                            ThreadPool::SchedulingParams::Fixed(4));
    VerifyExclusiveBincount(pool, /*total=*/1024,
                            ThreadPool::SchedulingParams::Adaptive(10000));
  }

  // Concurrent external callers sharing the same pool each get independent
  // exclusive [0, NumThreads()] worker ID sets.
  std::vector<std::unique_ptr<Thread>> callers;
  for (int c = 0; c < 3; ++c) {
    callers.emplace_back(
        Env::Default()->StartThread(ThreadOptions(), "caller", [&pool] {
          for (int i = 0; i < 4; ++i) {
            VerifyExclusiveBincount(pool, /*total=*/512,
                                    ThreadPool::SchedulingParams::Fixed(4));
          }
        }));
  }
  callers.clear();
}

TEST(ThreadPoolTest, OversubscribedPoolBlocksForExclusiveInRangeWorkerIds) {
  // 18 worker threads (3x oversubscribed) against 7 valid slots [0, 6].
  CustomIdThreadPool oversub(/*reported_num_threads=*/6, /*real_threads=*/18,
                             /*worker_tids=*/{-1});
  ThreadPool pool(&oversub);

  std::atomic<int> active_shards{0};
  std::atomic<int> max_active_shards{0};
  std::vector<int64_t> per_slot_counts(7, 0);
  std::vector<std::atomic<bool>> in_use(7);
  for (auto& f : in_use) f.store(false, std::memory_order_relaxed);
  std::atomic<bool> violation{false};

  pool.ParallelForWithWorkerId(
      /*total=*/72, ThreadPool::SchedulingParams::Fixed(1),
      [&](int64_t start, int64_t limit, int worker_id) {
        const int cur =
            active_shards.fetch_add(1, std::memory_order_relaxed) + 1;
        int prev = max_active_shards.load(std::memory_order_relaxed);
        while (cur > prev && !max_active_shards.compare_exchange_weak(
                                 prev, cur, std::memory_order_relaxed)) {
        }
        if (worker_id < 0 || worker_id > 6 ||
            in_use[worker_id].exchange(true, std::memory_order_relaxed)) {
          violation.store(true, std::memory_order_relaxed);
        } else {
          // Hold early slots briefly to force concurrent waiters onto the
          // slow-path CondVar handoff.
          if (start < 21) {
            Env::Default()->SleepForMicroseconds(50);
          }
          per_slot_counts[worker_id] += (limit - start);
          in_use[worker_id].store(false, std::memory_order_relaxed);
        }
        active_shards.fetch_sub(1, std::memory_order_relaxed);
      });

  EXPECT_FALSE(violation.load(std::memory_order_relaxed));
  EXPECT_LE(max_active_shards.load(std::memory_order_relaxed), 7);
  int64_t sum = 0;
  for (int64_t c : per_slot_counts) sum += c;
  EXPECT_EQ(sum, 72);

  for (int iter = 0; iter < 6; ++iter) {
    VerifyExclusiveBincount(pool, /*total=*/576,
                            ThreadPool::SchedulingParams::Fixed(4));
    VerifyExclusiveBincount(pool, /*total=*/576,
                            ThreadPool::SchedulingParams::Adaptive(10000));
  }
}

TEST(ThreadPoolTest, DuplicateNegativeOutOfBoundsAndNonPositiveNumThreads) {
  constexpr int kIntMin = std::numeric_limits<int>::min();
  constexpr int kIntMax = std::numeric_limits<int>::max();
  CustomIdThreadPool weird_ids(
      /*reported_num_threads=*/5, /*real_threads=*/10,
      /*worker_tids=*/{kIntMin, -99, -2, -1, 0, 0, 5, 6, 9999, kIntMax});
  ThreadPool weird_pool(&weird_ids);
  for (int iter = 0; iter < 6; ++iter) {
    VerifyExclusiveBincount(weird_pool, /*total=*/400,
                            ThreadPool::SchedulingParams::Fixed(4));
    VerifyExclusiveBincount(weird_pool, /*total=*/400,
                            ThreadPool::SchedulingParams::Adaptive(10000));
  }

  // Compliant pool preserves preferred legacy mapping raw_tid + 1.
  CustomIdThreadPool compliant(/*reported_num_threads=*/4, /*real_threads=*/4,
                               /*worker_tids=*/{0, 1, 2, 3});
  ThreadPool compliant_pool(&compliant);
  std::atomic<bool> mismatch{false};
  compliant_pool.ParallelForWithWorkerId(
      /*total=*/256, ThreadPool::SchedulingParams::Fixed(8),
      [&](int64_t, int64_t, int worker_id) {
        if (worker_id != compliant.CurrentThreadId() + 1) {
          mismatch.store(true, std::memory_order_relaxed);
        }
      });
  EXPECT_FALSE(mismatch.load(std::memory_order_relaxed));

  // UnboundedThreadPool-style NumThreads() <= 0 exposes only slot 0 and uses a
  // single fixed-block shard.
  for (int reported : {-1, 0}) {
    CustomIdThreadPool non_positive(reported, /*real_threads=*/6,
                                    /*worker_tids=*/{-1, 0, kIntMax});
    ThreadPool np_pool(&non_positive);
    EXPECT_EQ(np_pool.NumShardsUsedByFixedBlockSizeScheduling(10, 2), 1);
    VerifyExclusiveBincount(np_pool, /*total=*/256,
                            ThreadPool::SchedulingParams::Fixed(4));
    VerifyExclusiveBincount(np_pool, /*total=*/256,
                            ThreadPool::SchedulingParams::Adaptive(10000));
  }
}

TEST(ThreadPoolTest, WordBoundaryAndHeapBitmaskWorkerIdSlots) {
  // Exercises 63/64 single-word boundary and 127 (inline 2-word) -> 128/129
  // (3-word heap fallback) boundaries, including out-of-range worker IDs.
  for (int num_threads : {62, 63, 64, 126, 127, 128, 129}) {
    CustomIdThreadPool boundary_pool(
        /*reported_num_threads=*/num_threads, /*real_threads=*/8,
        /*worker_tids=*/
        {-1, 0, 62, 63, num_threads - 1, num_threads,
         std::numeric_limits<int>::max()});
    ThreadPool pool(&boundary_pool);
    VerifyExclusiveBincount(pool, /*total=*/512,
                            ThreadPool::SchedulingParams::Fixed(4));
  }

  // Exercise >128 distinct concurrent claims on the heap-allocated 3-word mask.
  CustomIdThreadPool heap_pool(/*reported_num_threads=*/130,
                               /*real_threads=*/16, /*worker_tids=*/{-1});
  ThreadPool pool(&heap_pool);
  VerifyExclusiveBincount(pool, /*total=*/1024,
                          ThreadPool::SchedulingParams::Fixed(4));
  VerifyExclusiveBincount(pool, /*total=*/1024,
                          ThreadPool::SchedulingParams::Adaptive(10000));
}

TEST(ThreadPoolTest, NestedParallelForWithWorkerId) {
  // Verify nested calls on both the work-stealing Eigen ThreadPool and an
  // oversubscribed all-(-1) custom pool (leaving spare worker threads for inner
  // fixed-block shards on the non-work-stealing FIFO queue).
  auto run_nested = [](ThreadPool& pool, int max_id, int64_t outer_total,
                       const ThreadPool::SchedulingParams& outer_params,
                       const ThreadPool::SchedulingParams& inner_params) {
    std::vector<int64_t> outer_counts(static_cast<size_t>(max_id) + 1, 0);
    std::atomic<int64_t> total_inner{0};
    pool.ParallelForWithWorkerId(
        outer_total, outer_params,
        [&](int64_t start, int64_t limit, int outer_id) {
          ASSERT_GE(outer_id, 0);
          ASSERT_LE(outer_id, max_id);
          outer_counts[outer_id] += (limit - start);

          std::vector<int64_t> inner_counts(static_cast<size_t>(max_id) + 1, 0);
          pool.ParallelForWithWorkerId(
              /*total=*/16, inner_params,
              [&](int64_t is, int64_t il, int inner_id) {
                ASSERT_GE(inner_id, 0);
                ASSERT_LE(inner_id, max_id);
                inner_counts[inner_id] += (il - is);
              });
          int64_t inner_sum = 0;
          for (int64_t c : inner_counts) inner_sum += c;
          EXPECT_EQ(inner_sum, 16);
          total_inner.fetch_add(inner_sum, std::memory_order_relaxed);
        });
    int64_t outer_sum = 0;
    for (int64_t c : outer_counts) outer_sum += c;
    EXPECT_EQ(outer_sum, outer_total);
    EXPECT_EQ(total_inner.load(std::memory_order_relaxed), outer_total * 16);
  };

  // Leave spare worker threads for inner shards because Eigen::Barrier::Wait
  // and BlockingCounter::Wait block the calling worker without work stealing.
  ThreadPool eigen_pool(Env::Default(), "nested_eigen", 8);
  run_nested(eigen_pool, /*max_id=*/8, /*outer_total=*/3,
             ThreadPool::SchedulingParams::Fixed(1),
             ThreadPool::SchedulingParams::Adaptive(10000));

  CustomIdThreadPool custom_all_minus_one(
      /*reported_num_threads=*/3, /*real_threads=*/12, /*worker_tids=*/{-1});
  ThreadPool custom_pool(&custom_all_minus_one);
  run_nested(custom_pool, /*max_id=*/3, /*outer_total=*/3,
             ThreadPool::SchedulingParams::Fixed(1),
             ThreadPool::SchedulingParams::Fixed(2));
}

TEST(ThreadPoolTest, FixedBlockSizeSchedulingHandlesZeroAndInt64MaxBounds) {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  ThreadPool pool(Env::Default(), "fixed_bounds", 4);

  // total == 0 is a no-op across fixed and adaptive APIs.
  std::atomic<int> calls{0};
  pool.TransformRangeConcurrently(4, 0, [&](int64_t, int64_t) { ++calls; });
  pool.ParallelFor(0, ThreadPool::SchedulingParams::Fixed(4),
                   [&](int64_t, int64_t) { ++calls; });
  pool.ParallelForWithWorkerId(0, ThreadPool::SchedulingParams::Fixed(4),
                               [&](int64_t, int64_t, int) { ++calls; });
  pool.ParallelForWithWorkerId(0, ThreadPool::SchedulingParams::Adaptive(1),
                               [&](int64_t, int64_t, int) { ++calls; });
  EXPECT_EQ(calls.load(), 0);

  // Degenerate block_size / total inputs return 1 shard without overflow.
  EXPECT_EQ(pool.NumShardsUsedByFixedBlockSizeScheduling(0, 4), 1);
  EXPECT_EQ(pool.NumShardsUsedByFixedBlockSizeScheduling(-5, 4), 1);
  EXPECT_EQ(pool.NumShardsUsedByFixedBlockSizeScheduling(kMin, 4), 1);
  EXPECT_EQ(pool.NumShardsUsedByFixedBlockSizeScheduling(kMax, 0), 1);
  EXPECT_EQ(pool.NumShardsUsedByFixedBlockSizeScheduling(kMax, -1), 1);
  EXPECT_EQ(pool.NumShardsUsedByFixedBlockSizeScheduling(kMax, kMin), 1);
  EXPECT_EQ(pool.NumShardsUsedByFixedBlockSizeScheduling(kMax, kMax), 1);

  // Large ranges near INT64_MAX partition contiguously without int64 overflow.
  const std::pair<int64_t, int64_t> cases[] = {
      {kMax, kMax - 1},
      {kMax, kMax / 2 + 2},
      {kMax, kMax / 2 + 1},
      {kMax - 1,
       6148914691236517205LL},  // 2 shards whose legacy midpoint overflows
      {kMax, kMax / 2},
      {kMax, kMax / 4},
  };
  for (const auto& [total, block_size] : cases) {
    const int64_t expected_shards = (total - 1) / block_size + 1;
    ASSERT_EQ(pool.NumShardsUsedByFixedBlockSizeScheduling(total, block_size),
              expected_shards);
    ASSERT_EQ(pool.NumShardsUsedByTransformRangeConcurrently(block_size, total),
              expected_shards);

    absl::Mutex ranges_mu;
    std::vector<std::pair<int64_t, int64_t>> ranges;
    pool.ParallelForWithWorkerId(
        total, ThreadPool::SchedulingParams::Fixed(block_size),
        [&](int64_t start, int64_t limit, int worker_id) {
          EXPECT_GE(worker_id, 0);
          EXPECT_LE(worker_id, pool.NumThreads());
          absl::MutexLock lock(ranges_mu);
          ranges.emplace_back(start, limit);
        });
    ASSERT_EQ(static_cast<int64_t>(ranges.size()), expected_shards);
    std::sort(ranges.begin(), ranges.end());
    int64_t cursor = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
      EXPECT_EQ(ranges[i].first, cursor);
      if (i + 1 < ranges.size()) {
        EXPECT_EQ(ranges[i].second - ranges[i].first, block_size);
      } else {
        EXPECT_EQ(ranges[i].second, total);
        EXPECT_LE(ranges[i].second - ranges[i].first, block_size);
      }
      cursor = ranges[i].second;
    }
  }
}

TEST(ThreadPoolDeathTest, RejectsNullPoolNegativeTotalAndInt32ShardOverflow) {
  EXPECT_DEATH_IF_SUPPORTED(
      {
        ThreadPool null_pool(static_cast<tsl::ThreadPoolInterface*>(nullptr));
      },
      "");

  ThreadPool pool(Env::Default(), "death_checks", 2);
  EXPECT_DEATH_IF_SUPPORTED(
      { pool.NumShardsUsedByFixedBlockSizeScheduling(3000000000LL, 1); }, "");
  EXPECT_DEATH_IF_SUPPORTED(
      {
        const int64_t over_half_int_max =
            static_cast<int64_t>(std::numeric_limits<int>::max()) / 2 + 1;
        pool.ParallelFor(over_half_int_max,
                         ThreadPool::SchedulingParams::Fixed(1),
                         [](int64_t, int64_t) {});
      },
      "");
  EXPECT_DEATH_IF_SUPPORTED(
      {
        pool.ParallelFor(-1, ThreadPool::SchedulingParams::Fixed(1),
                         [](int64_t, int64_t) {});
      },
      "");
}

TEST(ThreadPoolTest, ExecutorDestroysDroppedTasksAndReleasesCapturesEagerly) {
  class DroppingPool final : public tsl::ThreadPoolInterface {
   public:
    void Schedule(std::function<void()> fn) override {
      // Drop closure without invoking it (simulating shutdown cancellation).
      fn = nullptr;
    }
    int NumThreads() const override { return 1; }
    int CurrentThreadId() const override { return -1; }
  };

  DroppingPool dropping;
  ThreadPool drop_pool(&dropping);
  auto token = std::make_shared<int>(42);
  std::weak_ptr<int> weak = token;
  auto move_only_payload = std::make_unique<int>(99);
  drop_pool.AsExecutor()->Execute(
      [t = std::move(token), p = std::move(move_only_payload)]() mutable {
        (void)t;
        (void)p;
      });
  EXPECT_TRUE(weak.expired());

  // Even if Schedule retains a copy of the std::function wrapper after running
  // the task, captured move-only resources are released as soon as the task
  // completes.
  class RetainingPool final : public tsl::ThreadPoolInterface {
   public:
    void Schedule(std::function<void()> fn) override {
      retained_.push_back(fn);
      fn();
    }
    int NumThreads() const override { return 1; }
    int CurrentThreadId() const override { return 0; }
    void Clear() { retained_.clear(); }

   private:
    std::vector<std::function<void()>> retained_;
  };

  RetainingPool retaining;
  ThreadPool retain_pool(&retaining);
  auto active = std::make_shared<int>(7);
  std::weak_ptr<int> active_weak = active;
  int ran = 0;
  retain_pool.AsExecutor()->Execute([a = std::move(active), &ran]() mutable {
    EXPECT_EQ(*a, 7);
    ++ran;
  });
  EXPECT_EQ(ran, 1);
  EXPECT_TRUE(active_weak.expired());
  retaining.Clear();
  EXPECT_EQ(ran, 1);
}

}  // namespace
}  // namespace tsl::thread
