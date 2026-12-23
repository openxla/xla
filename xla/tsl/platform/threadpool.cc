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
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/synchronization/mutex.h"
#include "tsl/platform/blocking_counter.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/logging.h"

#ifdef DNNL_AARCH64_USE_ACL
#include "tsl/platform/cpu_info.h"
#endif  // DNNL_AARCH64_USE_ACL

#define EIGEN_USE_THREADS
#include "unsupported/Eigen/CXX11/Tensor"

#ifdef TENSORFLOW_THREADSCALING_EXPERIMENTAL
ABSL_FLAG(float, tensorflow_num_threads_scale_factor, 1.0,
          "Allows to scale all Tensorflow ThreadPools. Total number of threads "
          "in a given ThreadPool equals to num_threads * "
          "tensorflow_num_threads_scale_factor. Default scale factor of 1 is a "
          "no-op.");
#endif  // TENSORFLOW_THREADSCALING_EXPERIMENTAL

namespace tsl::thread {
namespace {

inline int CountTrailingZeros64(uint64_t x) {
#if defined(__clang__) || defined(__GNUC__)
  return __builtin_ctzll(x);
#else
  int n = 0;
  for (; (x & 1) == 0; x >>= 1) ++n;
  return n;
#endif
}

// Assigns each concurrent ParallelForWithWorkerId shard an exclusive worker ID
// in [0, max(num_threads, 0)], even when CurrentThreadId() returns -1 on pool
// workers, duplicates, or out-of-range values, or the pool oversubscribes.
class WorkerIdSlots {
 public:
  class ScopedSlot {
   public:
    ScopedSlot(WorkerIdSlots* slots, int raw_tid)
        : slots_(slots), id_(slots->Acquire(raw_tid)) {}
    ~ScopedSlot() { slots_->Release(id_); }
    ScopedSlot(const ScopedSlot&) = delete;
    ScopedSlot& operator=(const ScopedSlot&) = delete;
    int id() const { return id_; }

   private:
    WorkerIdSlots* slots_;
    int id_;
  };

  explicit WorkerIdSlots(int num_threads)
      : num_threads_(std::max(num_threads, 0)),
        num_slots_(static_cast<size_t>(num_threads_) + 1),
        num_words_((num_slots_ + 63) >> 6) {
    CHECK_LT(num_threads_, std::numeric_limits<int>::max());
    if (num_words_ <= inline_words_.size()) {
      words_ = inline_words_.data();
    } else {
      heap_words_ = std::make_unique<std::atomic<uint64_t>[]>(num_words_);
      words_ = heap_words_.get();
    }
    for (size_t w = 0; w < num_words_; ++w) {
      words_[w].store(0, std::memory_order_relaxed);
    }
    if (const size_t rem = num_slots_ & 63; rem != 0) {
      words_[num_words_ - 1].store(~((uint64_t{1} << rem) - 1),
                                   std::memory_order_relaxed);
    }
  }

 private:
  bool TryClaim(size_t slot) {
    const uint64_t bit = uint64_t{1} << (slot & 63);
    return (words_[slot >> 6].fetch_or(bit, std::memory_order_acquire) & bit) ==
           0;
  }

  int TryClaimAny(std::memory_order load_order) {
    for (size_t w = 0; w < num_words_; ++w) {
      uint64_t free_bits = ~words_[w].load(load_order);
      while (free_bits != 0) {
        const int bit_idx = CountTrailingZeros64(free_bits);
        const uint64_t bit = uint64_t{1} << bit_idx;
        if ((words_[w].fetch_or(bit, std::memory_order_acquire) & bit) == 0) {
          return static_cast<int>((w << 6) + bit_idx);
        }
        free_bits = ~words_[w].load(load_order);
      }
    }
    return -1;
  }

  int Acquire(int raw_tid) {
    const size_t preferred = (raw_tid >= 0 && raw_tid < num_threads_)
                                 ? static_cast<size_t>(raw_tid) + 1
                                 : 0;
    if (TryClaim(preferred)) return static_cast<int>(preferred);
    if (int slot = TryClaimAny(std::memory_order_relaxed); slot >= 0) {
      return slot;
    }
    absl::MutexLock lock(mu_);
    waiters_.fetch_add(1, std::memory_order_seq_cst);
    for (;;) {
      if (int slot = TryClaimAny(std::memory_order_seq_cst); slot >= 0) {
        waiters_.fetch_sub(1, std::memory_order_seq_cst);
        return slot;
      }
      cv_.Wait(&mu_);
    }
  }

  void Release(int slot) {
    const uint64_t bit = uint64_t{1} << (static_cast<size_t>(slot) & 63);
    words_[static_cast<size_t>(slot) >> 6].fetch_and(~bit,
                                                     std::memory_order_seq_cst);
    if (waiters_.load(std::memory_order_seq_cst) > 0) {
      absl::MutexLock lock(mu_);
      cv_.Signal();
    }
  }

  const int num_threads_;
  const size_t num_slots_;
  const size_t num_words_;
  std::array<std::atomic<uint64_t>, 2> inline_words_;
  std::unique_ptr<std::atomic<uint64_t>[]> heap_words_;
  std::atomic<uint64_t>* words_;
  std::atomic<int> waiters_{0};
  absl::Mutex mu_;
  absl::CondVar cv_;
};

}  // namespace

ThreadPool::ThreadPool(Env* env, const std::string& name, int num_threads)
    : ThreadPool(env, ThreadOptions(), name, num_threads, true, nullptr) {}

ThreadPool::ThreadPool(Env* env, const ThreadOptions& thread_options,
                       const std::string& name, int num_threads)
    : ThreadPool(env, thread_options, name, num_threads, true, nullptr) {}

ThreadPool::ThreadPool(Env* env, const ThreadOptions& thread_options,
                       const std::string& name, int num_threads,
                       bool low_latency_hint, Eigen::Allocator* allocator)
    : executor_(this) {
  CHECK_GE(num_threads, 1);

#ifdef DNNL_AARCH64_USE_ACL
  // To avoid cost of swapping in and out threads from running processes
  // we do not use all available cores to parallelise TF operations.
  if (num_threads == tsl::port::NumTotalCPUs() && num_threads >= 16) {
    num_threads = num_threads - 1;
  }
#endif  // DNNL_AARCH64_USE_ACL

#ifdef TENSORFLOW_THREADSCALING_EXPERIMENTAL
  CHECK_GT(absl::GetFlag(FLAGS_tensorflow_num_threads_scale_factor), 0);
  num_threads *= absl::GetFlag(FLAGS_tensorflow_num_threads_scale_factor);
  if (num_threads < 1) num_threads = 1;
#endif  // TENSORFLOW_THREADSCALING_EXPERIMENTAL

  owned_threadpool_ =
      std::unique_ptr<ThreadPoolInterface>(env->CreateThreadPoolInterface(
          thread_options, name, num_threads, low_latency_hint));
  underlying_threadpool_ = owned_threadpool_.get();
  threadpool_device_ = std::make_unique<Eigen::ThreadPoolDevice>(
      underlying_threadpool_, num_threads, allocator);
}

ThreadPool::ThreadPool(ThreadPoolInterface* user_threadpool) : executor_(this) {
  CHECK(user_threadpool != nullptr);
  underlying_threadpool_ = user_threadpool;
  threadpool_device_ = std::make_unique<Eigen::ThreadPoolDevice>(
      underlying_threadpool_, std::max(underlying_threadpool_->NumThreads(), 1),
      nullptr);
}

ThreadPool::~ThreadPool() {}

void ThreadPool::Schedule(std::function<void()> fn) {
  CHECK(fn != nullptr);
  underlying_threadpool_->Schedule(std::move(fn));
}

int ThreadPool::NumShardsUsedByFixedBlockSizeScheduling(
    const int64_t total, const int64_t block_size) {
  if (block_size <= 0 || total <= 1 || total <= block_size ||
      NumThreads() <= 1) {
    return 1;
  }
  const int64_t num_shards = (total - 1) / block_size + 1;
  CHECK_LE(num_shards, std::numeric_limits<int>::max());
  return static_cast<int>(num_shards);
}

int ThreadPool::NumShardsUsedByTransformRangeConcurrently(
    const int64_t block_size, const int64_t total) {
  return NumShardsUsedByFixedBlockSizeScheduling(total, block_size);
}

void ThreadPool::ParallelFor(int64_t total,
                             const SchedulingParams& scheduling_params,
                             const std::function<void(int64_t, int64_t)>& fn) {
  switch (scheduling_params.strategy()) {
    case SchedulingStrategy::kAdaptive: {
      if (scheduling_params.cost_per_unit().has_value()) {
        ParallelFor(total, *scheduling_params.cost_per_unit(), fn);
      }
      break;
    }
    case SchedulingStrategy::kFixedBlockSize: {
      if (scheduling_params.block_size().has_value()) {
        ParallelForFixedBlockSizeScheduling(
            total, *scheduling_params.block_size(), fn);
      }
      break;
    }
  }
}

void ThreadPool::TransformRangeConcurrently(
    const int64_t block_size, const int64_t total,
    const std::function<void(int64_t, int64_t)>& fn) {
  ParallelFor(total,
              SchedulingParams(SchedulingStrategy::kFixedBlockSize,
                               /*cost_per_unit=*/std::nullopt, block_size),
              fn);
}

// This functionality is similar to parallelFor, except that reasoning about
// the number of shards used is significantly easier.
void ThreadPool::ParallelForFixedBlockSizeScheduling(
    const int64_t total, const int64_t block_size,
    const std::function<void(int64_t, int64_t)>& fn) {
  CHECK_GE(total, 0);
  if (total == 0) {
    return;
  }
  const int num_shards_used =
      NumShardsUsedByFixedBlockSizeScheduling(total, block_size);
  if (num_shards_used == 1) {
    fn(0, total);
    return;
  }

  // Adapted from Eigen's parallelFor implementation. BlockingCounter stores a
  // waiter flag in bit 0, so initial_count must not exceed INT_MAX / 2.
  CHECK_LE(num_shards_used, std::numeric_limits<int>::max() / 2);
  BlockingCounter counter(num_shards_used);
  std::function<void(int64_t, int64_t)> handle_range =
      [=, &handle_range, &counter, &fn](int64_t first, int64_t last) {
        while (last - first > block_size) {
          // Find something near the midpoint which is a multiple of block size.
          const int64_t mid_blocks = ((last - first) / 2 - 1) / block_size + 1;
          const int64_t mid = first + mid_blocks * block_size;
          Schedule([=, &handle_range]() { handle_range(mid, last); });
          last = mid;
        }
        // Single block or less, execute directly.
        fn(first, last);
        counter.DecrementCount();  // The shard is done.
      };
  if (num_shards_used <= NumThreads()) {
    // Avoid a thread hop by running the root of the tree and one block on the
    // main thread.
    handle_range(0, total);
  } else {
    // Execute the root in the thread pool to avoid running work on more than
    // numThreads() threads.
    Schedule([=, &handle_range]() { handle_range(0, total); });
  }
  counter.Wait();
}

void ThreadPool::ParallelFor(int64_t total, int64_t cost_per_unit,
                             const std::function<void(int64_t, int64_t)>& fn) {
  CHECK_GE(total, 0);
  CHECK_EQ(total, (int64_t)(Eigen::Index)total);
  threadpool_device_->parallelFor(
      total, Eigen::TensorOpCost(0, 0, cost_per_unit),
      [&fn](Eigen::Index first, Eigen::Index last) { fn(first, last); });
}

void ThreadPool::ParallelForWithWorkerId(
    int64_t total, const SchedulingParams& scheduling_params,
    const std::function<void(int64_t, int64_t, int)>& fn) {
  if (total == 0) {
    return;
  }
  WorkerIdSlots slots(NumThreads());
  ParallelFor(total, scheduling_params,
              [this, &slots, &fn](int64_t start, int64_t limit) {
                // Guarantee an exclusive worker ID in [0, max(NumThreads(), 0)]
                // across the caller thread (CurrentThreadId() == -1) and pool
                // workers, including pools without unique per-worker IDs.
                WorkerIdSlots::ScopedSlot slot(&slots, CurrentThreadId());
                fn(start, limit, slot.id());
              });
}

int ThreadPool::NumThreads() const {
  return underlying_threadpool_->NumThreads();
}

int ThreadPool::CurrentThreadId() const {
  return underlying_threadpool_->CurrentThreadId();
}

void ThreadPool::ScheduleWithHint(std::function<void()> fn, int start,
                                  int limit) {
  underlying_threadpool_->ScheduleWithHint(std::move(fn), start, limit);
}

Eigen::ThreadPoolInterface* ThreadPool::AsEigenThreadPool() const {
  DCHECK(underlying_threadpool_ != nullptr);
  return underlying_threadpool_;
}

tsl::Executor* absl_nonnull ThreadPool::AsExecutor() { return &executor_; }

ThreadPool::ThreadPoolExecutor::ThreadPoolExecutor(ThreadPool* thread_pool)
    : thread_pool_(thread_pool) {}

void ThreadPool::ThreadPoolExecutor::Execute(Task task) {
  auto task_ptr = std::make_shared<Task>(std::move(task));
  thread_pool_->Schedule([task_ptr = std::move(task_ptr)]() mutable {
    Task local = std::move(*task_ptr);
    task_ptr.reset();
    std::move(local)();
  });
}

}  // namespace tsl::thread
