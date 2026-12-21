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

#include "xla/tsl/platform/priority.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace tsl {
namespace {

TEST(PriorityTest, DefaultValues) {
  constexpr Priority priority;
  EXPECT_EQ(priority.band, 0);
  EXPECT_EQ(priority.intra_band_order, std::nullopt);
}

TEST(PriorityTest, EqualityAndInequality) {
  constexpr Priority a{4, 10};
  constexpr Priority b{4, 10};
  constexpr Priority diff_band{5, 10};
  constexpr Priority diff_order{4, 11};
  constexpr Priority unset_order{4, std::nullopt};
  constexpr Priority unset_order_copy{4, std::nullopt};

  static_assert(a == b);
  static_assert(!(a != b));
  static_assert(a != diff_band);
  static_assert(!(a == diff_band));
  static_assert(a != diff_order);
  static_assert(a != unset_order);
  static_assert(unset_order == unset_order_copy);
  static_assert(!(unset_order != unset_order_copy));

  EXPECT_EQ(a, b);
  EXPECT_FALSE(a != b);
  EXPECT_NE(a, diff_band);
  EXPECT_FALSE(a == diff_band);
  EXPECT_NE(a, diff_order);
  EXPECT_FALSE(a == diff_order);
  EXPECT_NE(a, unset_order);
  EXPECT_FALSE(a == unset_order);
  EXPECT_EQ(unset_order, unset_order_copy);
  EXPECT_FALSE(unset_order != unset_order_copy);
}

TEST(PriorityTest, Ordering) {
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

  // Strictly increasing priority order (lowest priority first).
  constexpr std::array<Priority, 13> kOrdered = {{
      Priority{kMin, std::nullopt},
      Priority{kMin, kMin},
      Priority{0, std::nullopt},
      Priority{0, kMax},
      Priority{0, 10},
      Priority{0, 0},
      Priority{0, -1},
      Priority{0, kMin},
      Priority{1, std::nullopt},
      Priority{1, kMax},
      Priority{1, 0},
      Priority{kMax, std::nullopt},
      Priority{kMax, kMin},
  }};

  static_assert(kOrdered[1] < kOrdered[2]);
  static_assert(kOrdered[2] < kOrdered[3]);
  static_assert(kOrdered[3] < kOrdered[7]);
  static_assert(kOrdered[3] > kOrdered[2]);
  static_assert(kOrdered[2] <= kOrdered[2]);
  static_assert(kOrdered[2] >= kOrdered[2]);
  static_assert(!(kOrdered[3] <= kOrdered[2]));
  static_assert(!(kOrdered[2] >= kOrdered[3]));

  for (size_t i = 0; i < kOrdered.size(); ++i) {
    EXPECT_EQ(kOrdered[i], kOrdered[i]) << "i=" << i;
    EXPECT_FALSE(kOrdered[i] != kOrdered[i]) << "i=" << i;
    EXPECT_LE(kOrdered[i], kOrdered[i]) << "i=" << i;
    EXPECT_GE(kOrdered[i], kOrdered[i]) << "i=" << i;
    EXPECT_FALSE(kOrdered[i] < kOrdered[i]) << "i=" << i;
    EXPECT_FALSE(kOrdered[i] > kOrdered[i]) << "i=" << i;
    for (size_t j = i + 1; j < kOrdered.size(); ++j) {
      EXPECT_LT(kOrdered[i], kOrdered[j]) << "i=" << i << ", j=" << j;
      EXPECT_LE(kOrdered[i], kOrdered[j]) << "i=" << i << ", j=" << j;
      EXPECT_GT(kOrdered[j], kOrdered[i]) << "i=" << i << ", j=" << j;
      EXPECT_GE(kOrdered[j], kOrdered[i]) << "i=" << i << ", j=" << j;
      EXPECT_FALSE(kOrdered[j] < kOrdered[i]) << "i=" << i << ", j=" << j;
      EXPECT_FALSE(kOrdered[j] <= kOrdered[i]) << "i=" << i << ", j=" << j;
      EXPECT_FALSE(kOrdered[i] > kOrdered[j]) << "i=" << i << ", j=" << j;
      EXPECT_FALSE(kOrdered[i] >= kOrdered[j]) << "i=" << i << ", j=" << j;
      EXPECT_NE(kOrdered[i], kOrdered[j]) << "i=" << i << ", j=" << j;
      EXPECT_FALSE(kOrdered[i] == kOrdered[j]) << "i=" << i << ", j=" << j;
    }
  }
}

}  // namespace
}  // namespace tsl
