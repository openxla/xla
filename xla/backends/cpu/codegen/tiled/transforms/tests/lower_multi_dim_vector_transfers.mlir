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

// RUN: fusion_compiler_opt %s -xtile-cpu-lower-multi-dim-vector-transfers \
// RUN:   -split-input-file | FileCheck %s

func.func @roll_high_rank_masked_read_and_write(
    %src: memref<3x2x2x2x2x3xf32>, %dst: memref<3x2x2x2x2x3xf32>,
    %o0: index {xla.range = [0 : index, 2 : index]},
    %o5: index {xla.range = [0 : index, 2 : index]},
    %m0: index, %m5: index) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.create_mask %m0, %c2, %c2, %c2, %c2, %m5
      : vector<2x2x2x2x2x2xi1>
  %val = vector.transfer_read %src[%o0, %c0, %c0, %c0, %c0, %o5], %pad, %mask
      {in_bounds = [false, true, true, true, true, false]}
      : memref<3x2x2x2x2x3xf32>, vector<2x2x2x2x2x2xf32>
  vector.transfer_write %val, %dst[%o0, %c0, %c0, %c0, %c0, %o5], %mask
      {in_bounds = [false, true, true, true, true, false]}
      : vector<2x2x2x2x2x2xf32>, memref<3x2x2x2x2x3xf32>
  return
}
// CHECK-LABEL: func.func @roll_high_rank_masked_read_and_write(
// CHECK-NOT:   scf.if
// CHECK-NOT:   memref<vector<2x2x2x2x2x2xi1>>
// CHECK:       %[[RBUF:.*]] = memref.alloca() : memref<vector<2x2x2x2x2x2xf32>>
// CHECK:       %[[RROWS:.*]] = vector.type_cast %[[RBUF]] : memref<vector<2x2x2x2x2x2xf32>> to memref<2x2x2x2x2xvector<2xf32>>
// CHECK:       %[[FLAT:.*]] = memref.reinterpret_cast %[[RROWS]] to offset: [0], sizes: [32], strides: [1]
// CHECK:       scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK:         memref.store %{{.*}}, %[[FLAT]][%{{.*}}]
// CHECK:       }
// CHECK:       %[[RMASK:.*]] = vector.create_mask %{{.*}} : vector<2xi1>
// CHECK-COUNT-5: scf.for
// CHECK:       %[[ROW:.*]] = vector.transfer_read %{{.*}}, %{{.*}}, %[[RMASK]] {in_bounds = [true]} : memref<3x2x2x2x2x3xf32>, vector<2xf32>
// CHECK:       memref.store %[[ROW]], %[[RROWS]]
// CHECK:       %[[VEC:.*]] = memref.load %[[RBUF]][] : memref<vector<2x2x2x2x2x2xf32>>
// CHECK:       %[[WBUF:.*]] = memref.alloca() : memref<vector<2x2x2x2x2x2xf32>>
// CHECK:       memref.store %[[VEC]], %[[WBUF]][]
// CHECK:       %[[WMASK:.*]] = vector.create_mask %{{.*}} : vector<2xi1>
// CHECK-COUNT-5: scf.for
// CHECK:       vector.transfer_write %{{.*}}, %{{.*}}, %[[WMASK]] {in_bounds = [true]} : vector<2xf32>, memref<3x2x2x2x2x3xf32>

// -----

func.func @roll_high_rank_strided_inner(
    %src: memref<3x2x2x2x2x2xf32, strided<[64, 32, 16, 8, 4, 2]>>,
    %o0: index, %m0: index) -> vector<2x2x2x2x2x2xf32> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.create_mask %m0, %c2, %c2, %c2, %c2, %c2
      : vector<2x2x2x2x2x2xi1>
  %val = vector.transfer_read %src[%o0, %c0, %c0, %c0, %c0, %c0], %pad, %mask
      {in_bounds = [false, true, true, true, true, true]}
      : memref<3x2x2x2x2x2xf32, strided<[64, 32, 16, 8, 4, 2]>>,
        vector<2x2x2x2x2x2xf32>
  return %val : vector<2x2x2x2x2x2xf32>
}
// CHECK-LABEL: func.func @roll_high_rank_strided_inner(
// CHECK-NOT:   scf.if
// CHECK-NOT:   vector.transfer_read
// CHECK:       memref.alloca() : memref<vector<2x2x2x2x2x2xf32>>
// CHECK:       scf.for
// CHECK-COUNT-6: scf.for
// CHECK:       memref.load %{{.*}} : memref<3x2x2x2x2x2xf32, strided<[64, 32, 16, 8, 4, 2]>>
// CHECK:       vector.insert

// -----

func.func @preserve_low_rank_masked_transfer(
    %src: memref<100x3x70xf32>, %o0: index, %o2: index,
    %m0: index, %m2: index) -> vector<8x16x4xf32> {
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.create_mask %m0, %c3, %m2 : vector<8x16x4xi1>
  %val = vector.transfer_read %src[%o0, %c0, %o2], %pad, %mask
      : memref<100x3x70xf32>, vector<8x16x4xf32>
  return %val : vector<8x16x4xf32>
}
// CHECK-LABEL: func.func @preserve_low_rank_masked_transfer(
// CHECK-NOT:   memref.alloca
// CHECK:       vector.transfer_read %{{.*}} : memref<100x3x70xf32>, vector<8x16x4xf32>
