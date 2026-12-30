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

#ifndef XLA_TSL_PLATFORM_PRIORITY_H_
#define XLA_TSL_PLATFORM_PRIORITY_H_

#include <cstdint>
#include <optional>

namespace tsl {

// Generic two-level scheduling priority for runtime task queues.
//
// By convention, `band == 0` represents the default/normal priority: positive
// bands are higher priority than default, and negative bands are lower priority
// (e.g., sheddable or background work). Exact band magnitudes and
// `intra_band_order` scales are caller-defined; all producers sharing a queue
// or scheduler must agree on the encoding.
//
// Equality (`==`, `!=`) is memberwise. Ordering (`<`, `<=`, `>`, `>=`) ranks
// higher-priority values as greater: a larger `band` has higher priority;
// within the same `band`, a smaller `intra_band_order` has higher priority, and
// `std::nullopt` has strictly lower priority than any set `intra_band_order`
// (including `INT64_MAX`).
struct Priority {
  // Primary priority band (larger value means higher priority; `0` is the
  // default/normal priority, positive values are higher, negative values are
  // lower). Controls both scheduling order and eviction: a full queue only
  // evicts tasks with a strictly lower band.
  int64_t band = 0;

  // Optional ordering within the same band (smaller value is processed first;
  // `std::nullopt` is processed after any set value). Never causes eviction
  // within the same band; within the lowest band, tasks with an unset order are
  // evicted first, followed by those with the largest set order.
  std::optional<int64_t> intra_band_order = std::nullopt;

  // Explicitly define all six comparison operators (instead of defaulted `==`
  // and a custom `<=>`) to stay compatible with C++17 consumers of
  // `xla/tsl/platform` (e.g., standalone TSL, TFLite, and TensorFlow Serving).
  friend constexpr bool operator==(const Priority& lhs, const Priority& rhs) {
    return lhs.band == rhs.band && lhs.intra_band_order == rhs.intra_band_order;
  }

  friend constexpr bool operator!=(const Priority& lhs, const Priority& rhs) {
    return !(lhs == rhs);
  }

  friend constexpr bool operator<(const Priority& lhs, const Priority& rhs) {
    if (lhs.band != rhs.band) {
      return lhs.band < rhs.band;
    }
    if (!lhs.intra_band_order.has_value()) {
      return rhs.intra_band_order.has_value();
    }
    if (!rhs.intra_band_order.has_value()) {
      return false;
    }
    return *lhs.intra_band_order > *rhs.intra_band_order;
  }

  friend constexpr bool operator>(const Priority& lhs, const Priority& rhs) {
    return rhs < lhs;
  }

  friend constexpr bool operator<=(const Priority& lhs, const Priority& rhs) {
    return !(rhs < lhs);
  }

  friend constexpr bool operator>=(const Priority& lhs, const Priority& rhs) {
    return !(lhs < rhs);
  }
};

}  // namespace tsl

#endif  // XLA_TSL_PLATFORM_PRIORITY_H_
