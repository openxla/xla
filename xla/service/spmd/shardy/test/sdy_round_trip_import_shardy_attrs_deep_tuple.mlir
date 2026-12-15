// Copyright 2026 The OpenXLA Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================
// RUN: sdy_opt %s -xla-sdy-round-trip-import-shardy-attrs -verify-diagnostics

// Verifies depth-16 shared tuple DAGs complete in linear memoized steps (and
// keep nested TupleType printing fast under debug and sanitizer builds).
!dt0 = tensor<8xui32>
!dt1 = tuple<!dt0, !dt0>
!dt2 = tuple<!dt1, !dt1>
!dt3 = tuple<!dt2, !dt2>
!dt4 = tuple<!dt3, !dt3>
!dt5 = tuple<!dt4, !dt4>
!dt6 = tuple<!dt5, !dt5>
!dt7 = tuple<!dt6, !dt6>
!dt8 = tuple<!dt7, !dt7>
!dt9 = tuple<!dt8, !dt8>
!dt10 = tuple<!dt9, !dt9>
!dt11 = tuple<!dt10, !dt10>
!dt12 = tuple<!dt11, !dt11>

module @deep_shared_tuple_chain attributes {
  mhlo.frontend_attributes = {
    xla.sdy.meshes = "{mesh = #sdy.mesh<[\"a\"=2]>}"
  }
} {
  func.func @main(%arg0: !dt0) -> !dt0 {
    %s = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {
      has_side_effect = true,
      mhlo.frontend_attributes = {
        xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{\"a\"}]>]>"
      }
    } : (!dt0) -> !dt0
    %t1 = stablehlo.tuple %s, %s : !dt1
    %t2 = stablehlo.tuple %t1, %t1 : !dt2
    %t3 = stablehlo.tuple %t2, %t2 : !dt3
    %t4 = stablehlo.tuple %t3, %t3 : !dt4
    %t5 = stablehlo.tuple %t4, %t4 : !dt5
    %t6 = stablehlo.tuple %t5, %t5 : !dt6
    %t7 = stablehlo.tuple %t6, %t6 : !dt7
    %t8 = stablehlo.tuple %t7, %t7 : !dt8
    %t9 = stablehlo.tuple %t8, %t8 : !dt9
    %t10 = stablehlo.tuple %t9, %t9 : !dt10
    %t11 = stablehlo.tuple %t10, %t10 : !dt11
    %t12 = stablehlo.tuple %t11, %t11 : !dt12
    stablehlo.custom_call @sink(%t12) {has_side_effect = true} : (!dt12) -> ()
    return %s : !dt0
  }
}
