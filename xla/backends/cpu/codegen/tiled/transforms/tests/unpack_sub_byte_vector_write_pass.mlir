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
// RUN: fusion_compiler_opt %s \
// RUN:   -xtile-cpu-unpack-sub-byte-vector-write -split-input-file \
// RUN:   | FileCheck %s

func.func @unpacks_1d_read(%arg0 : memref<8xi1>) -> vector<2xi1> {
  // CHECK-DAG: %[[MASK:.*]] = ub.poison
  // CHECK-DAG: %[[C2:.*]] = arith.constant 2
  // CHECK-DAG: %[[C3:.*]] = arith.constant 3
  // CHECK: %[[READ0:.*]] = vector.transfer_read %arg0[%[[C2]]], %[[MASK]]
  // CHECK: %[[EXTRACT0:.*]] = vector.extract %[[READ0]][0]
  // CHECK: %[[READ1:.*]] = vector.transfer_read %arg0[%[[C3]]], %[[MASK]]
  // CHECK: %[[EXTRACT1:.*]] = vector.extract %[[READ1]][0]
  // CHECK: %[[RESULT:.*]] = vector.from_elements %[[EXTRACT0]], %[[EXTRACT1]]
  %mask = ub.poison : i1
  %c2 = arith.constant 2 : index
  %result = vector.transfer_read %arg0[%c2], %mask : memref<8xi1>, vector<2xi1>
  // CHECK: return %[[RESULT]]
  return %result : vector<2xi1>
}

//-----

func.func @ignores_trivial_case_read(%arg0 : memref<8xi1>) -> vector<1xi1> {
  // CHECK: %[[MASK:.*]] = ub.poison
  %mask = ub.poison : i1
  // CHECK-NEXT: %[[C2:.*]] = arith.constant 2
  %c2 = arith.constant 2 : index
  // CHECK-NEXT: %[[RESULT:.*]] = vector.transfer_read %arg0[%[[C2]]], %[[MASK]]
  %result = vector.transfer_read %arg0[%c2], %mask : memref<8xi1>, vector<1xi1>
  // CHECK-NEXT: return %[[RESULT]]
  return %result : vector<1xi1>
}

//-----

func.func @ignores_non_sub_byte_type_read(%arg0 : memref<8xi8>) -> vector<2xi8> {
  // CHECK: %[[MASK:.*]] = ub.poison
  %mask = ub.poison : i8
  // CHECK-NEXT: %[[C2:.*]] = arith.constant 2
  %c2 = arith.constant 2 : index
  // CHECK-NEXT: %[[RESULT:.*]] = vector.transfer_read %arg0[%[[C2]]], %[[MASK]]
  %result = vector.transfer_read %arg0[%c2], %mask : memref<8xi8>, vector<2xi8>
  // CHECK-NEXT: return %[[RESULT]]
  return %result : vector<2xi8>
}

//-----

func.func @unpacks_1d_write(%arg0 : vector<2xi1>, %arg1 : memref<8xi1>) {
  // CHECK-DAG: %[[C2:.*]] = arith.constant 2
  // CHECK-DAG: %[[C3:.*]] = arith.constant 3
  // CHECK: %[[ELEMENT0:.*]] = vector.extract %arg0[0]
  // CHECK: %[[VECTOR0:.*]] = vector.from_elements %[[ELEMENT0]]
  // CHECK: vector.transfer_write %[[VECTOR0]], %arg1[%[[C2]]]
  // CHECK: %[[ELEMENT1:.*]] = vector.extract %arg0[1]
  // CHECK: %[[VECTOR1:.*]] = vector.from_elements %[[ELEMENT1]]
  // CHECK: vector.transfer_write %[[VECTOR1]], %arg1[%[[C3]]]
  %c2 = arith.constant 2 : index
  vector.transfer_write %arg0, %arg1[%c2] : vector<2xi1>, memref<8xi1>
  // CHECK-NEXT: return
  return
}

//-----

func.func @ignores_trivial_case_write(%arg0 : vector<1xi1>, %arg1 : memref<8xi1>) {
  // CHECK: %[[C2:.*]] = arith.constant 2
  %c2 = arith.constant 2 : index
  // CHECK-NEXT: vector.transfer_write %arg0, %arg1[%[[C2]]]
  vector.transfer_write %arg0, %arg1[%c2] : vector<1xi1>, memref<8xi1>
  // CHECK-NEXT: return
  return
}

//-----

func.func @ignores_non_sub_byte_type_write(%arg0 : vector<2xi8>, %arg1 : memref<8xi8>) {
  // CHECK: %[[C2:.*]] = arith.constant 2
  %c2 = arith.constant 2 : index
  // CHECK-NEXT: vector.transfer_write %arg0, %arg1[%[[C2]]]
  vector.transfer_write %arg0, %arg1[%c2] : vector<2xi8>, memref<8xi8>
  // CHECK-NEXT: return
  return
}

// -----

#perm_d0_read = affine_map<(d0, d1) -> (d0)>
func.func @unpacks_2d_transposed_read(%arg0 : memref<4x8xi1>, %i : index, %j : index) -> vector<2xi1> {
  // CHECK-LABEL: @unpacks_2d_transposed_read
  // CHECK-SAME: (%[[MEM:.*]]: memref<4x8xi1>, %[[I:.*]]: index, %[[J:.*]]: index)
  // CHECK-DAG: %[[C1:.*]] = arith.constant 1 : index
  // CHECK: %[[READ0:.*]] = vector.transfer_read %[[MEM]][%[[I]], %[[J]]],
  // CHECK: %[[I1:.*]] = arith.addi %[[I]], %[[C1]] : index
  // CHECK: %[[READ1:.*]] = vector.transfer_read %[[MEM]][%[[I1]], %[[J]]],
  %pad = ub.poison : i1
  %result = vector.transfer_read %arg0[%i, %j], %pad {permutation_map = #perm_d0_read} : memref<4x8xi1>, vector<2xi1>
  return %result : vector<2xi1>
}

// -----

#perm_d0_write = affine_map<(d0, d1) -> (d0)>
func.func @unpacks_2d_transposed_write(%arg0 : vector<2xi1>, %arg1 : memref<4x8xi1>, %i : index, %j : index) {
  // CHECK-LABEL: @unpacks_2d_transposed_write
  // CHECK-SAME: (%[[VEC:.*]]: vector<2xi1>, %[[MEM:.*]]: memref<4x8xi1>, %[[I:.*]]: index, %[[J:.*]]: index)
  // CHECK-DAG: %[[C1:.*]] = arith.constant 1 : index
  // CHECK: vector.transfer_write %{{.*}}, %[[MEM]][%[[I]], %[[J]]]
  // CHECK: %[[I1:.*]] = arith.addi %[[I]], %[[C1]] : index
  // CHECK: vector.transfer_write %{{.*}}, %[[MEM]][%[[I1]], %[[J]]]
  vector.transfer_write %arg0, %arg1[%i, %j] {permutation_map = #perm_d0_write} : vector<2xi1>, memref<4x8xi1>
  return
}

// -----

#bcast = affine_map<() -> (0)>
func.func @unpacks_0d_broadcast_read(%arg0 : memref<i1>) -> vector<2xi1> {
  // CHECK-LABEL: @unpacks_0d_broadcast_read
  // CHECK-SAME: (%[[MEM:.*]]: memref<i1>)
  // CHECK: %[[READ0:.*]] = vector.transfer_read %[[MEM]][],
  // CHECK: %[[EXTRACT0:.*]] = vector.extract %[[READ0]][0]
  // CHECK: %[[READ1:.*]] = vector.transfer_read %[[MEM]][],
  // CHECK: %[[EXTRACT1:.*]] = vector.extract %[[READ1]][0]
  // CHECK: %[[RES:.*]] = vector.from_elements %[[EXTRACT0]], %[[EXTRACT1]] : vector<2xi1>
  // CHECK: return %[[RES]]
  %pad = ub.poison : i1
  %result = vector.transfer_read %arg0[], %pad {in_bounds = [true], permutation_map = #bcast} : memref<i1>, vector<2xi1>
  return %result : vector<2xi1>
}

// -----

func.func @ignores_scalable_vector_read(%arg0 : memref<8xi1>) -> vector<[4]xi1> {
  // CHECK-LABEL: @ignores_scalable_vector_read
  // CHECK: vector.transfer_read %arg0[%{{.*}}], %{{.*}} : memref<8xi1>, vector<[4]xi1>
  %pad = ub.poison : i1
  %c0 = arith.constant 0 : index
  %result = vector.transfer_read %arg0[%c0], %pad : memref<8xi1>, vector<[4]xi1>
  return %result : vector<[4]xi1>
}
