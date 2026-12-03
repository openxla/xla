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

// RUN: fusion_compiler_opt %s -xtile-cpu-drop-vector-unit-dims \
// RUN:   -split-input-file | FileCheck %s

func.func @drop_trailing_unit_dim(%arg0: vector<16x1xf32>) -> vector<16x1xf32> {
  %0 = math.isfinite %arg0 : vector<16x1xf32>
  %1 = arith.extui %0 : vector<16x1xi1> to vector<16x1xi8>
  %2 = arith.uitofp %1 : vector<16x1xi8> to vector<16x1xf32>
  return %2 : vector<16x1xf32>
}
// CHECK-LABEL: func.func @drop_trailing_unit_dim(
// CHECK-SAME:     %[[ARG0:.*]]: vector<16x1xf32>) -> vector<16x1xf32> {
// CHECK: %[[CAST_IN:.*]] = vector.shape_cast %[[ARG0]] : vector<16x1xf32> to vector<16xf32>
// CHECK: %[[FINITE:.*]] = math.isfinite %[[CAST_IN]] : vector<16xf32>
// CHECK: %[[EXTUI:.*]] = arith.extui %[[FINITE]] : vector<16xi1> to vector<16xi8>
// CHECK: %[[UITOFP:.*]] = arith.uitofp %[[EXTUI]] : vector<16xi8> to vector<16xf32>
// CHECK: vector.shape_cast %[[UITOFP]] : vector<16xf32> to vector<16x1xf32>

// -----

func.func @drop_leading_unit_dim(%arg0: vector<1x16xf32>, %arg1: vector<1x16xf32>) -> vector<1x16xf32> {
  %0 = arith.addf %arg0, %arg1 : vector<1x16xf32>
  return %0 : vector<1x16xf32>
}
// CHECK-LABEL: func.func @drop_leading_unit_dim(
// CHECK-SAME:     %[[ARG0:.*]]: vector<1x16xf32>, %[[ARG1:.*]]: vector<1x16xf32>) -> vector<1x16xf32> {
// CHECK: %[[CAST_A:.*]] = vector.shape_cast %[[ARG0]] : vector<1x16xf32> to vector<16xf32>
// CHECK: %[[CAST_B:.*]] = vector.shape_cast %[[ARG1]] : vector<1x16xf32> to vector<16xf32>
// CHECK: %[[ADD:.*]] = arith.addf %[[CAST_A]], %[[CAST_B]] : vector<16xf32>
// CHECK: vector.shape_cast %[[ADD]] : vector<16xf32> to vector<1x16xf32>

// -----

func.func @drop_leading_and_trailing_unit_dims(%arg0: vector<1x16x1xf32>) -> vector<1x16x1xf32> {
  %0 = math.absf %arg0 : vector<1x16x1xf32>
  return %0 : vector<1x16x1xf32>
}
// CHECK-LABEL: func.func @drop_leading_and_trailing_unit_dims(
// CHECK-SAME:     %[[ARG0:.*]]: vector<1x16x1xf32>) -> vector<1x16x1xf32> {
// CHECK: %[[CAST_IN:.*]] = vector.shape_cast %[[ARG0]] : vector<1x16x1xf32> to vector<16xf32>
// CHECK: %[[ABS:.*]] = math.absf %[[CAST_IN]] : vector<16xf32>
// CHECK: vector.shape_cast %[[ABS]] : vector<16xf32> to vector<1x16x1xf32>

// -----

func.func @no_unit_dims(%arg0: vector<16xf32>, %arg1: vector<16xf32>) -> vector<16xf32> {
  %0 = arith.addf %arg0, %arg1 : vector<16xf32>
  return %0 : vector<16xf32>
}
// CHECK-LABEL: func.func @no_unit_dims(
// CHECK-SAME:     %[[ARG0:.*]]: vector<16xf32>, %[[ARG1:.*]]: vector<16xf32>) -> vector<16xf32> {
// CHECK-NOT: vector.shape_cast
// CHECK:     arith.addf %[[ARG0]], %[[ARG1]] : vector<16xf32>

// -----

func.func @transfer_read_non_identity_layout_unit_dim(
    %arg0: memref<2x1x2x1xf32, #xtile.layout<[3, 1, 0, 2]>>, %c0: index) -> vector<2x1x2x1xf32> {
  %pad = arith.constant 0.0 : f32
  %0 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %pad {in_bounds = [true, true, true, true]} : memref<2x1x2x1xf32, #xtile.layout<[3, 1, 0, 2]>>, vector<2x1x2x1xf32>
  return %0 : vector<2x1x2x1xf32>
}
// CHECK-LABEL: func.func @transfer_read_non_identity_layout_unit_dim(
// CHECK-SAME:     %[[ARG0:.*]]: memref<2x1x2x1xf32, #xtile.layout<[3, 1, 0, 2]>>, %[[C0:.*]]: index) -> vector<2x1x2x1xf32> {
// CHECK-NOT:  memref.subview
// CHECK:      %[[VIEW:.*]] = memref.reinterpret_cast %[[ARG0]] to offset: [0], sizes: [2, 2], strides: [1, 2] : memref<2x1x2x1xf32, #xtile.layout<[3, 1, 0, 2]>> to memref<2x2xf32, strided<[1, 2]>>
// CHECK:      %[[READ:.*]] = vector.transfer_read %[[VIEW]][%[[C0]], %[[C0]]], %{{.*}} {in_bounds = [true, true]} : memref<2x2xf32, strided<[1, 2]>>, vector<2x2xf32>
// CHECK:      vector.shape_cast %[[READ]] : vector<2x2xf32> to vector<2x1x2x1xf32>

// -----

func.func @masked_transfer_and_scf_if_drop_trailing_unit_dims(
    %src: memref<3x2x1x1xf32>, %dst: memref<3x2x1x1xf32>,
    %cond: i1, %o0: index, %m0: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %pad = arith.constant 0.0 : f32
  %val = scf.if %cond -> (vector<2x2x1x1xf32>) {
    %r = vector.transfer_read %src[%o0, %c0, %c0, %c0], %pad
        {in_bounds = [true, true, true, true]}
        : memref<3x2x1x1xf32>, vector<2x2x1x1xf32>
    scf.yield %r : vector<2x2x1x1xf32>
  } else {
    %mask = vector.create_mask %m0, %c2, %c1, %c1 : vector<2x2x1x1xi1>
    %r = vector.transfer_read %src[%o0, %c0, %c0, %c0], %pad, %mask
        {in_bounds = [false, true, true, true]}
        : memref<3x2x1x1xf32>, vector<2x2x1x1xf32>
    scf.yield %r : vector<2x2x1x1xf32>
  }
  %sum = arith.addf %val, %val : vector<2x2x1x1xf32>
  %wmask = vector.create_mask %m0, %c2, %c1, %c1 : vector<2x2x1x1xi1>
  vector.transfer_write %sum, %dst[%o0, %c0, %c0, %c0], %wmask
      {in_bounds = [false, true, true, true]}
      : vector<2x2x1x1xf32>, memref<3x2x1x1xf32>
  return
}
// CHECK-LABEL: func.func @masked_transfer_and_scf_if_drop_trailing_unit_dims(
// CHECK-NOT:   vector<2x2x1x1x
// CHECK:       %[[IF:.*]] = scf.if %{{.*}} -> (vector<2x2xf32>) {
// CHECK:         vector.transfer_read %{{.*}} {in_bounds = [true, true]} : memref<3x2xf32, strided<[2, 1]>>, vector<2x2xf32>
// CHECK:       } else {
// CHECK:         %[[RMASK:.*]] = vector.create_mask %{{.*}}, %{{.*}} : vector<2x2xi1>
// CHECK:         vector.transfer_read %{{.*}}, %{{.*}}, %[[RMASK]] {in_bounds = [false, true]} : memref<3x2xf32, strided<[2, 1]>>, vector<2x2xf32>
// CHECK:       }
// CHECK:       %[[ADD:.*]] = arith.addf %[[IF]], %[[IF]] : vector<2x2xf32>
// CHECK:       %[[WMASK:.*]] = vector.create_mask %{{.*}}, %{{.*}} : vector<2x2xi1>
// CHECK:       vector.transfer_write %[[ADD]], %{{.*}}, %[[WMASK]] {in_bounds = [false, true]} : vector<2x2xf32>, memref<3x2xf32, strided<[2, 1]>>

// -----

func.func @transfer_read_dynamic_dropped_offsets(
    %src: memref<4x8x2xf32>, %i0: index, %i1: index, %i2: index) -> vector<1x8x1xf32> {
  %pad = arith.constant 0.0 : f32
  %0 = vector.transfer_read %src[%i0, %i1, %i2], %pad
      {in_bounds = [true, true, true]} : memref<4x8x2xf32>, vector<1x8x1xf32>
  return %0 : vector<1x8x1xf32>
}
// CHECK-LABEL: func.func @transfer_read_dynamic_dropped_offsets(
// CHECK-SAME:    %[[SRC:.*]]: memref<4x8x2xf32>, %[[I0:.*]]: index, %[[I1:.*]]: index, %[[I2:.*]]: index)
// CHECK:       %[[C16:.*]] = arith.constant 16 : index
// CHECK:       %[[MUL:.*]] = arith.muli %[[I0]], %[[C16]] : index
// CHECK:       %[[OFF:.*]] = arith.addi %[[MUL]], %[[I2]] : index
// CHECK:       %[[VIEW:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [%[[OFF]]], sizes: [8], strides: [2] : memref<4x8x2xf32> to memref<8xf32, strided<[2], offset: ?>>
// CHECK:       %[[READ:.*]] = vector.transfer_read %[[VIEW]][%[[I1]]], %{{.*}} {in_bounds = [true]} : memref<8xf32, strided<[2], offset: ?>>, vector<8xf32>
// CHECK:       vector.shape_cast %[[READ]] : vector<8xf32> to vector<1x8x1xf32>

// -----

func.func @create_mask_unknown_unit_dim(%u: index, %m: index) -> vector<8x1xi1> {
  %0 = vector.create_mask %m, %u : vector<8x1xi1>
  return %0 : vector<8x1xi1>
}
// CHECK-LABEL: func.func @create_mask_unknown_unit_dim(
// CHECK-SAME:    %[[U:.*]]: index, %[[M:.*]]: index)
// CHECK:       %[[POS:.*]] = arith.cmpi sgt, %[[U]], %{{.*}} : index
// CHECK:       %[[ADJ:.*]] = arith.select %[[POS]], %[[M]], %{{.*}} : index
// CHECK:       %[[MASK:.*]] = vector.create_mask %[[ADJ]] : vector<8xi1>
// CHECK:       vector.shape_cast %[[MASK]] : vector<8xi1> to vector<8x1xi1>

