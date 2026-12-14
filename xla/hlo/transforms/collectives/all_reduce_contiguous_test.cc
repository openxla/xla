/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/all_reduce_contiguous.h"

#include <gtest/gtest.h>

#include <optional>

#include "absl/strings/string_view.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla {
namespace {

using AllReduceContiguousTest = HloHardwareIndependentTestBase;

TEST_F(AllReduceContiguousTest, Simple) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule module

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    p0 = f32[128] parameter(0)
    p1 = f32[4,4] parameter(1)
    ROOT crs = (f32[128], f32[4,4]) all-reduce(p0, p1), to_apply=add,
      frontend_attributes={collective_group_key="g0"}
  }

  // CHECK:       %[[B0:.+]] = f32[128]{0} bitcast(%p0)
  // CHECK:       %[[B1:.+]] = f32[16]{0} bitcast(%p1)
  // CHECK:       %[[CONCAT:.+]] = f32[144]{0} concatenate(%[[B0]], %[[B1]])
  // CHECK:       %[[AR:.+]] = f32[144]{0} all-reduce(%[[CONCAT]])
  // CHECK-SAME:    frontend_attributes={collective_group_key="g0"}
  // CHECK-DAG:   %[[S0:.+]] = f32[128]{0} slice(%[[AR]]), slice={[0:128]}
  // CHECK-DAG:   %[[S1:.+]] = f32[16]{0} slice(%[[AR]]), slice={[128:144]}
  // CHECK-DAG:   %[[R0:.+]] = f32[128]{0} bitcast(%[[S0]])
  // CHECK-DAG:   %[[R1:.+]] = f32[4,4]{1,0} bitcast(%[[S1]])
  // CHECK:       ROOT {{.*}} tuple(%[[R0]], %[[R1]])
  // CHECK-NOT:   frontend_attributes
  )hlo";

  RunAndFilecheckHloRewrite(kHlo, AllReduceContiguous());
}

TEST_F(AllReduceContiguousTest, CollectivesGroup) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule module

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  grouped {
    p0 = f32[128] parameter(0)
    p1 = f32[4,4] parameter(1)
    p2 = f32[8] parameter(2)
    ar = (f32[128], f32[4,4]) all-reduce(p0, p1), to_apply=add
    ar.0 = f32[128] get-tuple-element(ar), index=0
    ar.1 = f32[4,4] get-tuple-element(ar), index=1
    other = f32[8] all-reduce(p2), to_apply=add
    ROOT out = (f32[128], f32[8], f32[4,4]) tuple(ar.0, other, ar.1)
  }

  ENTRY main {
    p0 = f32[128] parameter(0)
    p1 = f32[4,4] parameter(1)
    p2 = f32[8] parameter(2)
    start = ((f32[128], f32[4,4], f32[8]), (f32[128], f32[8], f32[4,4]))
      async-start(p0, p1, p2), calls=grouped,
      frontend_attributes={_collectives_group=""}
    ROOT done = (f32[128], f32[8], f32[4,4]) async-done(start)
  }

  // CHECK:     %grouped
  // CHECK-DAG:   %[[P2:.+]] = f32[8]{0} parameter(0)
  // CHECK-DAG:   %[[FLAT:.+]] = f32[144]{0} parameter(1)
  // CHECK-DAG:   %[[OTHER:.+]] = f32[8]{0} all-reduce(%[[P2]])
  // CHECK-DAG:   %[[AR:.+]] = f32[144]{0} all-reduce(%[[FLAT]])
  // CHECK:       ROOT {{.*}} tuple(%[[OTHER]], %[[AR]])

  // CHECK:     ENTRY
  // CHECK:       %[[CONCAT:.+]] = f32[144]{0} concatenate
  // CHECK:       %[[START:.+]] = {{.*}} async-start(%p2{{.*}}, %[[CONCAT]])
  // CHECK-SAME:    frontend_attributes={_collectives_group=""}
  // CHECK:       %[[DONE:.+]] = (f32[8]{0}, f32[144]{0}) async-done(%[[START]])
  // CHECK-DAG:   %[[OUT1:.+]] = {{.*}} get-tuple-element(%[[DONE]]), index=1
  // CHECK-DAG:   %[[OUT0:.+]] = {{.*}} get-tuple-element(%[[DONE]]), index=0
  // CHECK-DAG:   %[[S0:.+]] = f32[128]{0} slice(%[[OUT1]]), slice={[0:128]}
  // CHECK-DAG:   %[[S1:.+]] = f32[16]{0} slice(%[[OUT1]]), slice={[128:144]}
  // CHECK-DAG:   %[[B0:.+]] = f32[128]{0} bitcast(%[[S0]])
  // CHECK-DAG:   %[[B1:.+]] = f32[4,4]{1,0} bitcast(%[[S1]])
  // CHECK:       ROOT {{.*}} tuple(%[[B0]], %[[OUT0]], %[[B1]])
  )hlo";

  RunAndFilecheckHloRewrite(kHlo, AllReduceContiguous());
}

TEST_F(AllReduceContiguousTest, AsyncAllReduce) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule module

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  wrapped {
    p0 = f32[128] parameter(0)
    p1 = f32[4,4] parameter(1)
    ROOT ar = (f32[128], f32[4,4]) all-reduce(p0, p1), to_apply=add
  }

  ENTRY main {
    p0 = f32[128] parameter(0)
    p1 = f32[4,4] parameter(1)
    start = ((f32[128], f32[4,4]), (f32[128], f32[4,4])) async-start(p0, p1),
      calls=wrapped
    ROOT done = (f32[128], f32[4,4]) async-done(start)
  }

  // CHECK:       %[[CONCAT:.+]] = f32[144]{0} concatenate
  // CHECK:       %[[START:.+]] = {{.*}} all-reduce-start(%[[CONCAT]])
  // CHECK:       %[[DONE:.+]] = f32[144]{0} all-reduce-done(%[[START]])
  // CHECK-DAG:   %[[S0:.+]] = f32[128]{0} slice(%[[DONE]]), slice={[0:128]}
  // CHECK-DAG:   %[[S1:.+]] = f32[16]{0} slice(%[[DONE]]), slice={[128:144]}
  // CHECK-DAG:   %[[B0:.+]] = f32[128]{0} bitcast(%[[S0]])
  // CHECK-DAG:   %[[B1:.+]] = f32[4,4]{1,0} bitcast(%[[S1]])
  // CHECK:       ROOT {{.*}} tuple(%[[B0]], %[[B1]])
  )hlo";

  RunAndFilecheckHloRewrite(kHlo, AllReduceContiguous());
}

TEST_F(AllReduceContiguousTest, NonMainThreadAsync) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule module

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  wrapped {
    p0 = f32[128] parameter(0)
    p1 = f32[4,4] parameter(1)
    ROOT ar = (f32[128], f32[4,4]) all-reduce(p0, p1), to_apply=add
  }

  ENTRY main {
    p0 = f32[128] parameter(0)
    p1 = f32[4,4] parameter(1)
    start = ((f32[128], f32[4,4]), (f32[128], f32[4,4])) async-start(p0, p1),
      calls=wrapped, async_execution_thread="parallel"
    ROOT done = (f32[128], f32[4,4]) async-done(start)
  }

  // CHECK:     %wrapped
  // CHECK:       %[[CONCAT:.+]] = f32[144]{0} concatenate
  // CHECK:       %[[AR:.+]] = f32[144]{0} all-reduce(%[[CONCAT]])
  // CHECK-DAG:   %[[S0:.+]] = f32[128]{0} slice(%[[AR]]), slice={[0:128]}
  // CHECK-DAG:   %[[S1:.+]] = f32[16]{0} slice(%[[AR]]), slice={[128:144]}
  // CHECK:       ROOT {{.*}} tuple

  // CHECK:     ENTRY
  // CHECK:       %[[START:.+]] = {{.*}} async-start(%p0{{.*}}, %p1{{.*}})
  // CHECK:       ROOT {{.*}} async-done(%[[START]])
  )hlo";

  RunAndFilecheckHloRewrite(kHlo, AllReduceContiguous());
}

// The concatenate can't move out of the collectives group when an all-reduce
// operand is computed inside of it.
TEST_F(AllReduceContiguousTest, NonParameterOperand) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule module

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  grouped {
    p0 = f32[128] parameter(0)
    p1 = f32[16] parameter(1)
    p1.bitcast = f32[4,4] bitcast(p1)
    ROOT ar = (f32[128], f32[4,4]) all-reduce(p0, p1.bitcast), to_apply=add
  }

  ENTRY main {
    p0 = f32[128] parameter(0)
    p1 = f32[16] parameter(1)
    start = ((f32[128], f32[16]), (f32[128], f32[4,4])) async-start(p0, p1),
      calls=grouped, frontend_attributes={_collectives_group=""}
    ROOT done = (f32[128], f32[4,4]) async-done(start)
  }
  )hlo";

  RunAndFilecheckHloRewrite(kHlo, AllReduceContiguous(), std::nullopt);
}

}  // namespace
}  // namespace xla
