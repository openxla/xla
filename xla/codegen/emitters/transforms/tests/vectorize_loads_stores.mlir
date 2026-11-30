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
// RUN: emitters_opt -allow-unregistered-dialect %s -split-input-file \
// RUN: -xla-vectorize-loads-stores="gpu_device_info='cuda_compute_capability {major: 6}'" -cse -canonicalize \
// RUN: | FileCheck %s

// RUN: emitters_opt -allow-unregistered-dialect %s -split-input-file \
// RUN: -xla-vectorize-loads-stores="target_type=cpu" -cse -canonicalize \
// RUN: | FileCheck %s

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-vectorize-loads-stores="gpu_device_info='cuda_compute_capability {major: 9}'" -cse -canonicalize \
// RUN: | FileCheck %s --check-prefix=CHECK-HOPPER

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-vectorize-loads-stores="gpu_device_info='oneapi_compute_capability {architecture: \"xe2hpg\"}'" -cse -canonicalize \
// RUN: | FileCheck %s --check-prefix=CHECK-ONEAPI

#map = #xla.indexing_map<"(d0)[s0] -> (d0 * 2 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
func.func @simple_read(%arg0: tensor<128xf32>) -> (f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.0 : f32
  %outer = scf.for %i = %c0 to %c64 step %c1 iter_args(%iter = %cst) -> f32 {
    %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<128xf32>
      %added = arith.addf %iter1, %extracted : f32
      scf.yield %added : f32
    }
    scf.yield %inner : f32
  }
  return %outer : f32
}
// CHECK: #[[$MAP:.*]] = #xla.indexing_map<"(d0) -> (d0 * 2), domain: d0 in [0, 63]">
// CHECK-LABEL: @simple_read
// CHECK-SAME:     (%[[ARG0:.*]]: tensor
// CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:   %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:   %[[C64:.*]] = arith.constant 64 : index
// CHECK:       scf.for %[[I:.*]] = %[[C0]] to %[[C64]] step %[[C1]] iter_args(%[[ITER:.*]] =
// CHECK:         %[[BASE:.*]] = xla.apply_indexing #[[$MAP]](%[[I]])
// CHECK-NEXT:    %[[V:.*]] = vector.transfer_read %[[ARG0]][%[[BASE]]]
// CHECK-NEXT:    scf.for %[[J:.*]] = %[[C0]]
// CHECK-NEXT:      vector.extract %[[V]][%[[J]]]
// CHECK-NEXT:      addf

// -----

#map = #xla.indexing_map<"(d0)[s0] -> (d0 * 4 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 3]">
func.func @simple_read2(%arg0: tensor<256xf16>) -> (f16) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.0 : f16
  %outer = scf.for %i = %c0 to %c64 step %c1 iter_args(%iter = %cst) -> f16 {
    %inner = scf.for %j = %c0 to %c4 step %c1 iter_args(%iter1 = %iter) -> f16 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<256xf16>
      %added = arith.addf %iter1, %extracted : f16
      scf.yield %added : f16
    }
    scf.yield %inner : f16
  }
  return %outer : f16
}
// CHECK: #[[$MAP:.*]] = #xla.indexing_map<"(d0) -> (d0 * 4), domain: d0 in [0, 63]">
// CHECK-LABEL: @simple_read2
// CHECK-SAME:     (%[[ARG0:.*]]: tensor
// CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:   %[[C4:.*]] = arith.constant 4 : index
// CHECK-DAG:   %[[C64:.*]] = arith.constant 64 : index
// CHECK:       scf.for %[[I:.*]] = %[[C0]] to %[[C64]] step %[[C1]] iter_args(%[[ITER:.*]] =
// CHECK:         %[[BASE:.*]] = xla.apply_indexing #[[$MAP]](%[[I]])
// CHECK-NEXT:    %[[V:.*]] = vector.transfer_read %[[ARG0]][%[[BASE]]]
// CHECK-NEXT:    scf.for %[[J:.*]] = %[[C0]]
// CHECK-NEXT:      vector.extract %[[V]][%[[J]]]
// CHECK-NEXT:      addf

// -----

#map = #xla.indexing_map<"(d0)[s0] -> (d0 * 8 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 7]">
func.func @simple_read3(%arg0: tensor<512xi8>) -> (i8) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0 : i8
  %outer = scf.for %i = %c0 to %c64 step %c1 iter_args(%iter = %cst) -> i8 {
    %inner = scf.for %j = %c0 to %c8 step %c1 iter_args(%iter1 = %iter) -> i8 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<512xi8>
      %added = arith.addi %iter1, %extracted : i8
      scf.yield %added : i8
    }
    scf.yield %inner : i8
  }
  return %outer : i8
}
// CHECK: #[[$MAP:.*]] = #xla.indexing_map<"(d0) -> (d0 * 8), domain: d0 in [0, 63]">
// CHECK-LABEL: @simple_read3
// CHECK-SAME:     (%[[ARG0:.*]]: tensor
// CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:   %[[C8:.*]] = arith.constant 8 : index
// CHECK-DAG:   %[[C64:.*]] = arith.constant 64 : index
// CHECK:       scf.for %[[I:.*]] = %[[C0]] to %[[C64]] step %[[C1]] iter_args(%[[ITER:.*]] =
// CHECK:         %[[BASE:.*]] = xla.apply_indexing #[[$MAP]](%[[I]])
// CHECK-NEXT:    %[[V:.*]] = vector.transfer_read %[[ARG0]][%[[BASE]]]
// CHECK-NEXT:    scf.for %[[J:.*]] = %[[C0]]
// CHECK-NEXT:      vector.extract %[[V]][%[[J]]]
// CHECK-NEXT:      addi

// -----

#map = #xla.indexing_map<"(d0)[s0] -> ((((d0 * 4 + s0) floordiv 3) mod 16) * 3 + (d0 * 4 + s0) mod 3),"
  "domain: d0 in [0, 15], s0 in [0, 3]">
func.func @read_with_non_simplified_indexing_map(%arg0: tensor<48xi8>) -> (i8) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %cst = arith.constant 0 : i8
  %outer = scf.for %i = %c0 to %c16 step %c1 iter_args(%iter = %cst) -> i8 {
    %inner = scf.for %j = %c0 to %c4 step %c1 iter_args(%iter1 = %iter) -> i8 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<48xi8>
      %added = arith.addi %iter1, %extracted : i8
      scf.yield %added : i8
    }
    scf.yield %inner : i8
  }
  return %outer : i8
}
// CHECK: #[[$MAP:.*]] = #xla.indexing_map<"(d0) -> ((d0 mod 12) * 4), domain: d0 in [0, 15]">
// CHECK-LABEL: @read_with_non_simplified_indexing_map
// CHECK-SAME:     (%[[ARG0:.*]]: tensor<48xi8>)
// CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
// CHECK:       scf.for %[[I:[^ ]+]] = %[[C0]]
// CHECK:         %[[BASE:.*]] = xla.apply_indexing #[[$MAP]](%[[I]])
// CHECK-NEXT:    %[[V:.*]] = vector.transfer_read %[[ARG0]][%[[BASE]]], {{.*}} : tensor<48xi8>, vector<4xi8>
// CHECK-NEXT:    scf.for %[[J:[^ ]+]] = %[[C0]]
// CHECK-NEXT:      vector.extract %[[V]][%[[J]]] : i8 from vector<4xi8>

// -----

#map = #xla.indexing_map<"(d0)[s0] -> (d0 * 2 + s0 + 1),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
func.func @misaligned_indexing_map(%arg0: tensor<128xf32>) -> (f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c63 = arith.constant 63 : index
  %cst = arith.constant 0.0 : f32
  %outer = scf.for %i = %c0 to %c63 step %c1 iter_args(%iter = %cst) -> f32 {
    %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<128xf32>
      %added = arith.addf %iter1, %extracted : f32
      scf.yield %added : f32
    }
    scf.yield %inner : f32
  }
  return %outer : f32
}
// CHECK-LABEL: @misaligned_indexing_map
// CHECK-NOT: vector.transfer_read

// -----

#map = #xla.indexing_map<"(d0)[s0] -> (d0 * 3 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
func.func @misaligned_indexing_map_2(%arg0: tensor<128xf32>) -> (f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c63 = arith.constant 63 : index
  %cst = arith.constant 0.0 : f32
  %outer = scf.for %i = %c0 to %c63 step %c1 iter_args(%iter = %cst) -> f32 {
    %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<128xf32>
      %added = arith.addf %iter1, %extracted : f32
      scf.yield %added : f32
    }
    scf.yield %inner : f32
  }
  return %outer : f32
}
// CHECK-LABEL: @misaligned_indexing_map_2
// CHECK-NOT: vector.transfer_read

// -----

#map = #xla.indexing_map<"(d0)[s0] -> (3 * d0 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
func.func @misaligned_shape(%arg0: tensor<192xf32>) -> (f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.0 : f32
  %outer = scf.for %i = %c0 to %c64 step %c1 iter_args(%iter = %cst) -> f32 {
    %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<192xf32>
      %added = arith.addf %iter1, %extracted : f32
      scf.yield %added : f32
    }
    scf.yield %inner : f32
  }
  return %outer : f32
}
// CHECK-LABEL: @misaligned_shape
// CHECK-NOT: vector.transfer_read

// -----

#map = #xla.indexing_map<"(d0)[s0] -> (d0 + s0 * 2),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
func.func @wrong_stride(%arg0: tensor<128xf32>) -> (f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c63 = arith.constant 63 : index
  %cst = arith.constant 0.0 : f32
  %outer = scf.for %i = %c0 to %c63 step %c1 iter_args(%iter = %cst) -> f32 {
    %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<128xf32>
      %added = arith.addf %iter1, %extracted : f32
      scf.yield %added : f32
    }
    scf.yield %inner : f32
  }
  return %outer : f32
}
// CHECK-LABEL: @wrong_stride
// CHECK-NOT: vector.transfer_read

// -----

// We could vectorize this as a float vector load of double the size, but we
// don't currently.
#map = #xla.indexing_map<"(d0)[s0] -> (2 * d0 + s0),"
  "domain: d0 in [0, 127], s0 in [0, 1]">
func.func @simple_read_complex(%arg0: tensor<128xcomplex<f32>>, %i: index) -> (complex<f32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %cst = complex.constant [0.0 : f32, 0.0 : f32] : complex<f32>
  %loop = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter = %cst) -> complex<f32> {
    %idx = xla.apply_indexing #map(%i)[%j]
    %extracted = tensor.extract %arg0[%idx] : tensor<128xcomplex<f32>>
    %added = complex.add %iter, %extracted : complex<f32>
    scf.yield %added : complex<f32>
  }
  return %loop : complex<f32>
}

// CHECK-LABEL: @simple_read_complex
// CHECK-NOT: vector.transfer_read

// -----

// This is vectorizable, but not currently supported.
func.func @layout(%arg0: tensor<2x64xf32, dense<[0, 1]> : tensor<2xi64>>) -> (f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.0 : f32
  %outer = scf.for %i = %c0 to %c64 step %c1 iter_args(%iter = %cst) -> f32 {
    %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
      %extracted = tensor.extract %arg0[%j, %i]
        : tensor<2x64xf32, dense<[0, 1]> : tensor<2xi64>>
      %added = arith.addf %iter1, %extracted : f32
      scf.yield %added : f32
    }
    scf.yield %inner : f32
  }
  return %outer : f32
}
// CHECK-LABEL: @layout
// CHECK-NOT: vector.transfer_read

// -----

func.func @simple_write(%arg0: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %cst = arith.constant 0.0 : f32
  %loop = scf.for %j = %c0 to %c4 step %c1 iter_args(%iter = %arg0) -> tensor<64xf32> {
    %inserted = tensor.insert %cst into %iter[%j] : tensor<64xf32>
    scf.yield %inserted : tensor<64xf32>
  }
  return %loop : tensor<64xf32>
}
// CHECK-LABEL: @simple_write
// CHECK-SAME:     (%[[ARG0:.*]]: tensor{{.*}})
// CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
// CHECK:       %[[V:.*]] = scf.for
// CHECK-SAME:      (vector<4xf32>)
// CHECK-NEXT:    vector.insert
// CHECK-NEXT:    scf.yield
// CHECK:       %[[WRITTEN:.*]] = vector.transfer_write %[[V]], %[[ARG0]][%[[C0]]]
// CHECK-NEXT:  return %[[WRITTEN]]

// -----

func.func @write_with_use(%arg0: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 2 : index
  %cst = arith.constant 0.0 : f32
  %loop = scf.for %j = %c0 to %c4 step %c1 iter_args(%iter = %arg0) -> tensor<64xf32> {
    %inserted = tensor.insert %cst into %iter[%j] : tensor<64xf32>
    "dummy.op1"(%inserted) : (tensor<64xf32>) -> ()
    scf.yield %inserted : tensor<64xf32>
  }
  return %loop : tensor<64xf32>
}
// CHECK-LABEL: @write_with_use
// CHECK-NOT:   transfer_write

// -----

  func.func @write_not_to_iter_arg(%arg0: tensor<64xf32>) -> tensor<64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 2 : index
    %cst = arith.constant 0.0 : f32
    %loop = scf.for %j = %c0 to %c4 step %c1 iter_args(%iter = %arg0) -> tensor<64xf32> {
      %inserted = tensor.insert %cst into %arg0[%j] : tensor<64xf32>
      scf.yield %inserted : tensor<64xf32>
    }
    return %loop : tensor<64xf32>
  }

// CHECK-LABEL: @write_not_to_iter_arg
// CHECK-NOT:   transfer_write

// -----

func.func @write_not_yielded(%arg0: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 2 : index
  %cst = arith.constant 0.0 : f32
  %loop = scf.for %j = %c0 to %c4 step %c1 iter_args(%iter = %arg0) -> tensor<64xf32> {
    %inserted = tensor.insert %cst into %arg0[%j] : tensor<64xf32>
    scf.yield %arg0 : tensor<64xf32>
  }
  return %loop : tensor<64xf32>
}
// CHECK-LABEL: @write_not_yielded
// CHECK-NOT:   transfer_write

// -----

#map = #xla.indexing_map<"(d0, d1)[s0] -> (d1 * 2 + d0 + s0 * 512),"
  "domain: d0 in [0, 7], d1 in [0, 255], s0 in [0, 7]">
#map1 = #xla.indexing_map<
  "(d0, d1, d2)[s0] -> (d0 * 32 + d2 * 2 + d1 + s0 * 512),"
  "domain: d0 in [0, 7], d1 in [0, 1], d2 in [0, 255], s0 in [0, 7]">
func.func @multiple(%arg0: tensor<131072xf32>, %arg1: tensor<4096xbf16>,
      %arg2: tensor<32xf32>, %arg3: tensor<131072xf32>,
      %arg4: index) -> (tensor<131072xf32>, f32) {
  %cst = arith.constant 1.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %extracted1 = tensor.extract %arg2[%arg4] : tensor<32xf32>
  %0:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%iter0 = %arg3, %iter1 = %cst) -> (tensor<131072xf32>, f32) {
    %1:2 = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter2 = %iter0, %iter3 = %iter1) -> (tensor<131072xf32>, f32) {
      %2 = xla.apply_indexing #map(%j, %arg4)[%i]
      %idx = xla.apply_indexing #map1(%i, %j, %arg4)[%i]
      %extracted2 = tensor.extract %arg0[%idx] : tensor<131072xf32>
      %extracted3 = tensor.extract %arg1[%2] : tensor<4096xbf16>
      %3 = arith.extf %extracted3 : bf16 to f32
      %4 = arith.addf %extracted2, %3 : f32
      %5 = arith.addf %extracted1, %4 : f32
      %6 = arith.addf %iter3, %5 : f32
      %inserted = tensor.insert %5 into %iter2[%idx] : tensor<131072xf32>
      scf.yield %inserted, %6 : tensor<131072xf32>, f32
    }
    scf.yield %1#0, %1#1 : tensor<131072xf32>, f32
  }
  return %0#0, %0#1 : tensor<131072xf32>, f32
}
// CHECK-DAG: #[[$MAP:.*]] = #xla.indexing_map<"(d0, d1) -> (d0 * 2 + d1 * 512), domain: d0 in [0, 255], d1 in [0, 7]">
// CHECK-DAG: #[[$MAP1:.*]] = #xla.indexing_map<"(d0, d1, d2) -> (d0 * 32 + d1 * 2 + d2 * 512), domain: d0 in [0, 7], d1 in [0, 255], d2 in [0, 7]">
// CHECK-LABEL: @multiple
// CHECK-SAME: (%[[ARG0:.*]]: tensor{{.*}}, %[[ARG1:.*]]: tensor{{.*}}, %[[ARG2:.*]]: tensor{{.*}}, %[[ARG3:.*]]: tensor{{.*}}, %[[ARG4:.*]]: index)
// CHECK:      %[[C0:.*]] = arith.constant 0 : index
// CHECK:      scf.for %[[I:.*]] = %[[C0]]
// CHECK-DAG:  %[[BASE:.*]] = xla.apply_indexing #[[$MAP]](%[[ARG4]], %[[I]])
// CHECK-DAG:  %[[IDX:.*]] = xla.apply_indexing #[[$MAP1]](%[[I]], %[[ARG4]], %[[I]])
// CHECK:      %[[READ1:.*]] = vector.transfer_read %[[ARG1]][%[[BASE]]]
// CHECK:      %[[READ2:.*]] = vector.transfer_read %[[ARG0]][%[[IDX]]]
// CHECK:      %[[INNER:.*]]:2 = scf.for %[[J:.*]] = %[[C0]] {{.*}} iter_args(%[[F:.*]] = {{.*}}, %[[V:.*]] = {{.*}}) -> (f32, vector<2xf32>)
// CHECK-DAG:  vector.extract %[[READ1]][%[[J]]]
// CHECK-DAG:  vector.extract %[[READ2]][%[[J]]]
// CHECK:      extf
// CHECK-NEXT: addf
// CHECK-NEXT: %[[TO_INSERT:.*]] = arith.addf
// CHECK-NEXT: %[[TO_YIELD:.*]] = arith.addf
// CHECK-NEXT: %[[V_NEXT:.*]] = vector.insert %[[TO_INSERT]], %[[V]] [%[[J]]]
// CHECK-NEXT: scf.yield %[[TO_YIELD]], %[[V_NEXT]]
// CHECK:      %[[WRITTEN:.*]] = vector.transfer_write %[[INNER]]#1, %{{.*}}[%[[IDX]]]
// CHECK:      scf.yield %[[WRITTEN]], %[[INNER]]#0

// -----

#map = #xla.indexing_map<"(d0)[s0] -> ((d0 * 4) mod 64 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
func.func @remainder_with_modulo(%arg0: tensor<128xf32>) -> (f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c63 = arith.constant 63 : index
  %cst = arith.constant 0.0 : f32
  %outer = scf.for %i = %c0 to %c63 step %c1 iter_args(%iter = %cst) -> f32 {
    %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<128xf32>
      %added = arith.addf %iter1, %extracted : f32
      scf.yield %added : f32
    }
    scf.yield %inner : f32
  }
  return %outer : f32
}
// CHECK: #[[$MAP:.*]] = #xla.indexing_map<"(d0) -> ((d0 mod 16) * 4),
// CHECK-LABEL: @remainder_with_modulo
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: scf.for %[[I:.*]] = %[[C0]]
// CHECK: %[[BASE:.*]] = xla.apply_indexing #[[$MAP]](%[[I]]
// CHECK: vector.transfer_read {{.*}}[%[[BASE]]]

// -----

#map = #xla.indexing_map<"(d0)[s0] -> ((d0 * 4) mod 65 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
func.func @remainder_with_modulo_misaligned(%arg0: tensor<128xf32>) -> (f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c63 = arith.constant 63 : index
  %cst = arith.constant 0.0 : f32
  %outer = scf.for %i = %c0 to %c63 step %c1 iter_args(%iter = %cst) -> f32 {
    %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<128xf32>
      %added = arith.addf %iter1, %extracted : f32
      scf.yield %added : f32
    }
    scf.yield %inner : f32
  }
  return %outer : f32
}
// CHECK-LABEL: @remainder_with_modulo_misaligned
// CHECK-NOT: vector.transfer_read

// -----

#map0 = #xla.indexing_map<"(d0) -> (d0 + 5),"
  "domain: d0 in [0, 63]">
#map1 = #xla.indexing_map<"(d0)[s0] -> (d0 * 2 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
module {
  func.func @apply_indexing_sequence(%arg0: tensor<128xf32>) -> (f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c63 = arith.constant 63 : index
    %cst = arith.constant 0.0 : f32
    %outer = scf.for %i = %c0 to %c63 step %c1 iter_args(%iter = %cst) -> f32 {
      %offset = xla.apply_indexing #map0(%i)
      %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
        %idx = xla.apply_indexing #map1(%offset)[%j]
        %extracted = tensor.extract %arg0[%idx] : tensor<128xf32>
        %added = arith.addf %iter1, %extracted : f32
        scf.yield %added : f32
      }
      scf.yield %inner : f32
    }
    return %outer : f32
  }
}

// CHECK: #[[$MAP0:.*]] = #xla.indexing_map<"(d0) -> (d0 * 2 + 10),
// CHECK-SAME:                                  domain: d0 in [0, 63]">
// CHECK-LABEL: @apply_indexing_sequence
// CHECK: %[[BASE:.*]] = xla.apply_indexing #[[$MAP0]]
// CHECK: vector.transfer_read {{.*}}[%[[BASE]]]

// -----


#map0 = #xla.indexing_map<"(d0) -> (d0 + 5),"
  "domain: d0 in [0, 63]">
#map1 = #xla.indexing_map<"(d0)[s0] -> (d0 * 2 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
module {
  func.func @apply_indexing_sequence_same_block(%arg0: tensor<128xf32>) -> (f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c63 = arith.constant 63 : index
    %cst = arith.constant 0.0 : f32
    %outer = scf.for %i = %c0 to %c63 step %c1 iter_args(%iter = %cst) -> f32 {
      %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> f32 {
        // Usually, this will be hoisted by LICM or folded, so we do not detect
        // this pattern.
        %offset = xla.apply_indexing #map0(%i)
        %idx = xla.apply_indexing #map1(%offset)[%j]
        %extracted = tensor.extract %arg0[%idx] : tensor<128xf32>
        %added = arith.addf %iter1, %extracted : f32
        scf.yield %added : f32
      }
      scf.yield %inner : f32
    }
    return %outer : f32
  }
}

// CHECK-LABEL: @apply_indexing_sequence_same_block
// CHECK-NOT: vector.transfer_read

// -----

func.func @simple_atomic_rmw(%arg0: tensor<2xf32>) -> tensor<2xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c42 = arith.constant 42.0 : f32
  %loop = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter = %arg0)
  -> tensor<2xf32> {
    %atomic = xla.atomic_rmw %iter[%j] : tensor<2xf32> {
      ^bb0(%current: f32):
        %add = arith.addf %current, %c42 : f32
        xla.yield %add : f32
      }
    scf.yield %atomic : tensor<2xf32>
  }
  return %loop : tensor<2xf32>
}

// CHECK-HOPPER-LABEL:       @simple_atomic_rmw
// CHECK-HOPPER-SAME:          (%[[ARG0:.*]]: tensor{{.*}})
// CHECK-HOPPER-DAG:           %[[C0:.*]] = arith.constant 0 : index
// CHECK-HOPPER:               %[[INIT:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK-HOPPER:               %[[LOOP:.*]] = scf.for
// CHECK-HOPPER-SAME:          iter_args(%[[ITER:.*]] = %[[INIT]])
// CHECK-HOPPER-NEXT:            vector.insert
// CHECK-HOPPER-NEXT:            scf.yield
// CHECK-HOPPER:               xla.atomic_rmw %[[ARG0]]
// CHECK-HOPPER-NEXT:            ^bb0(%[[CURRENT:.*]]: vector<2xf32>):
// CHECK-HOPPER-NEXT:              arith.addf %[[CURRENT]], %[[LOOP]]

// -----

func.func @sub_atomic_rmw(%arg0: tensor<2xf32>, %arg1: f32)
    -> tensor<2xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %loop = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter = %arg0)
  -> tensor<2xf32> {
    %atomic = xla.atomic_rmw %iter[%j] : tensor<2xf32> {
      ^bb0(%current: f32):
        %sub = arith.subf %current, %arg1 : f32
        xla.yield %sub : f32
      }
    scf.yield %atomic : tensor<2xf32>
  }
  return %loop : tensor<2xf32>
}

// CHECK-HOPPER-LABEL:       @sub_atomic_rmw
// CHECK-HOPPER-SAME:          (%[[ARG0:.*]]: tensor{{.*}}, %[[ARG1:.*]]: f32)
// CHECK-HOPPER-DAG:           %[[C0:.*]] = arith.constant 0 : index
// CHECK-HOPPER:               %[[INIT:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK-HOPPER:               %[[LOOP:.*]] = scf.for
// CHECK-HOPPER-SAME:          iter_args(%[[ITER:.*]] = %[[INIT]])
// CHECK-HOPPER:                 %[[NEG:.*]] = arith.negf %[[ARG1]] : f32
// CHECK-HOPPER:                 vector.insert %[[NEG]]
// CHECK-HOPPER:               xla.atomic_rmw %[[ARG0]]
// CHECK-HOPPER-NEXT:            ^bb0(%[[CURRENT:.*]]: vector<2xf32>):
// CHECK-HOPPER-NEXT:              arith.addf %[[CURRENT]], %[[LOOP]]

// -----

func.func @atomic_rmw_in_body_modifier(%arg0: tensor<2xf32>, %arg1: f32)
    -> tensor<2xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3.0 : f32
  %loop = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter = %arg0)
      -> tensor<2xf32> {
    %atomic = xla.atomic_rmw %iter[%j] : tensor<2xf32> {
      ^bb0(%current: f32):
        %scaled = arith.mulf %arg1, %c3 : f32
        %add = arith.addf %current, %scaled : f32
        xla.yield %add : f32
    }
    scf.yield %atomic : tensor<2xf32>
  }
  return %loop : tensor<2xf32>
}

// CHECK-HOPPER-LABEL:       @atomic_rmw_in_body_modifier
// CHECK-HOPPER-SAME:          (%[[ARG0:.*]]: tensor{{.*}}, %[[ARG1:.*]]: f32)
// CHECK-HOPPER:               %[[INIT:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK-HOPPER:               %[[LOOP:.*]] = scf.for
// CHECK-HOPPER-SAME:          iter_args(%[[ITER:.*]] = %[[INIT]])
// CHECK-HOPPER:                 %[[SCALED:.*]] = arith.mulf %[[ARG1]], %{{.*}} : f32
// CHECK-HOPPER:                 vector.insert %[[SCALED]]
// CHECK-HOPPER:               xla.atomic_rmw %[[ARG0]]
// CHECK-HOPPER-NEXT:            ^bb0(%[[CURRENT:.*]]: vector<2xf32>):
// CHECK-HOPPER-NEXT:              arith.addf %[[CURRENT]], %[[LOOP]]

// -----

func.func @already_vectorized_atomic_rmw_in_body_modifier(
    %arg0: tensor<4xf32>, %v: vector<2xf32>, %s: vector<2xf32>) -> tensor<4xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%iter = %arg0)
      -> tensor<4xf32> {
    %rmw = xla.atomic_rmw %iter[%i] : tensor<4xf32> {
      ^bb0(%cur: vector<2xf32>):
        %scaled = arith.mulf %v, %s : vector<2xf32>
        %sum = arith.subf %cur, %scaled : vector<2xf32>
        xla.yield %sum : vector<2xf32>
    }
    scf.yield %rmw : tensor<4xf32>
  }
  return %res : tensor<4xf32>
}
// CHECK-HOPPER-LABEL: @already_vectorized_atomic_rmw_in_body_modifier
// CHECK-HOPPER:       scf.for
// CHECK-HOPPER:         %[[SCALED:.*]] = arith.mulf %{{.*}}, %{{.*}} : vector<2xf32>
// CHECK-HOPPER:         xla.atomic_rmw
// CHECK-HOPPER-NEXT:    ^bb0(%[[CUR:.*]]: vector<2xf32>):
// CHECK-HOPPER-NEXT:      arith.subf %[[CUR]], %[[SCALED]] : vector<2xf32>

// -----

func.func @shared_memory_atomic_rmw_not_vectorized(%out: tensor<2xf32>, %x: f32)
    -> tensor<2xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %sh = xla_gpu.allocate_shared : tensor<2xf32>
  %loop = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter = %sh)
      -> tensor<2xf32> {
    %rmw = xla.atomic_rmw %iter[%j] : tensor<2xf32> {
      ^bb0(%cur: f32):
        %add = arith.addf %cur, %x : f32
        xla.yield %add : f32
    }
    scf.yield %rmw : tensor<2xf32>
  }
  %synced = xla_gpu.sync_threads %loop : tensor<2xf32>
  %v = tensor.extract %synced[%c0] : tensor<2xf32>
  %res = tensor.insert %v into %out[%c0] : tensor<2xf32>
  return %res : tensor<2xf32>
}
// CHECK-HOPPER-LABEL: @shared_memory_atomic_rmw_not_vectorized
// CHECK-HOPPER-NOT:   vector<2xf32>
// CHECK-HOPPER:       scf.for
// CHECK-HOPPER:         xla.atomic_rmw
// CHECK-HOPPER-NEXT:    ^bb0(%{{.*}}: f32):
// CHECK-HOPPER-NOT:   vector<2xf32>
// CHECK-HOPPER:       return

// -----

func.func @shared_memory_after_transfer_write_not_vectorized(
    %out: tensor<4xf32>, %x: f32) -> tensor<4xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %sh = xla_gpu.allocate_shared : tensor<4xf32>
  %init = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %sh)
      -> tensor<4xf32> {
    %ins = tensor.insert %x into %acc[%i] : tensor<4xf32>
    scf.yield %ins : tensor<4xf32>
  }
  %synced = xla_gpu.sync_threads %init : tensor<4xf32>
  %res = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc2 = %synced)
      -> tensor<4xf32> {
    %rmw = xla.atomic_rmw %acc2[%j] : tensor<4xf32> {
      ^bb0(%cur: f32):
        %add = arith.addf %cur, %x : f32
        xla.yield %add : f32
    }
    scf.yield %rmw : tensor<4xf32>
  }
  %synced2 = xla_gpu.sync_threads %res : tensor<4xf32>
  %v = tensor.extract %synced2[%c0] : tensor<4xf32>
  %final = tensor.insert %v into %out[%c0] : tensor<4xf32>
  return %final : tensor<4xf32>
}
// CHECK-HOPPER-LABEL: @shared_memory_after_transfer_write_not_vectorized
// CHECK-HOPPER:       vector.transfer_write
// CHECK-HOPPER:       scf.for
// CHECK-HOPPER:         xla.atomic_rmw
// CHECK-HOPPER-NEXT:    ^bb0(%{{.*}}: f32):

// -----

func.func @zero_element_tensor_atomic_rmw_not_vectorized(
    %arg0: tensor<0xf32>, %arg1: f32) -> tensor<0xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %loop = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter = %arg0)
      -> tensor<0xf32> {
    %rmw = xla.atomic_rmw %iter[%j] : tensor<0xf32> {
      ^bb0(%cur: f32):
        %add = arith.addf %cur, %arg1 : f32
        xla.yield %add : f32
    }
    scf.yield %rmw : tensor<0xf32>
  }
  return %loop : tensor<0xf32>
}
// CHECK-HOPPER-LABEL: @zero_element_tensor_atomic_rmw_not_vectorized
// CHECK-HOPPER-NOT:   vector<2xf32>
// CHECK-HOPPER:       xla.atomic_rmw
// CHECK-HOPPER-NEXT:  ^bb0(%{{.*}}: f32):

// -----

func.func @fold_insert_extract(%in: tensor<64xf32>, %out: tensor<64xf32>)
    -> tensor<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 2 : index
  %loop = scf.for %j = %c0 to %c4 step %c1 iter_args(%out_ = %out) -> tensor<64xf32> {
    %extracted = tensor.extract %in[%j] : tensor<64xf32>
    %inserted = tensor.insert %extracted into %out_[%j] : tensor<64xf32>
    scf.yield %inserted : tensor<64xf32>
  }
  return %loop : tensor<64xf32>
}
// CHECK-LABEL: @fold_insert_extract
// CHECK-NOT:   scf.for
// CHECK:         vector.transfer_read
// CHECK-NEXT:    vector.transfer_write


// -----

func.func @fold_insert_extract_two_results(
    %arg0: tensor<8xf64>, %arg1: tensor<8xf64>,
    %arg2: tensor<8xf64>, %arg3: tensor<8xf64>, %arg4: tensor<8xf64>)
      -> (tensor<8xf64>, tensor<8xf64>) {
  %cst = arith.constant 0.00e+00 : f64
  %cst_0 = arith.constant dense<0.00e+00> : vector<4xf64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %18 = vector.transfer_read %arg1[%c0], %cst {in_bounds = [true]}
    : tensor<8xf64>, vector<4xf64>
  %16 = vector.transfer_read %arg2[%c0], %cst {in_bounds = [true]}
    : tensor<8xf64>, vector<4xf64>
  %20 = vector.transfer_read %arg0[%c0], %cst {in_bounds = [true]}
    : tensor<8xf64>, vector<4xf64>
  %21:4 = scf.for %i = %c0 to %c4 step %c1
      iter_args(%arg6 = %arg3, %arg7 = %arg4, %arg8 = %cst_0, %arg9 = %cst_0)
      -> (tensor<8xf64>, tensor<8xf64>, vector<4xf64>, vector<4xf64>) {
    %24 = vector.extract %20[%i] : f64 from vector<4xf64>
    %25 = vector.extract %18[%i] : f64 from vector<4xf64>
    %26 = arith.addf %24, %25 : f64
    %27 = vector.extract %16[%i] : f64 from vector<4xf64>
    %28 = vector.insert %27, %arg8 [%i] : f64 into vector<4xf64>
    %29 = vector.insert %26, %arg9 [%i] : f64 into vector<4xf64>
    scf.yield %arg6, %arg7, %28, %29
      : tensor<8xf64>, tensor<8xf64>, vector<4xf64>, vector<4xf64>
  }
  %22 = vector.transfer_write %21#3, %arg3[%c0] {in_bounds = [true]}
    : vector<4xf64>, tensor<8xf64>
  %23 = vector.transfer_write %21#2, %arg4[%c0] {in_bounds = [true]}
    : vector<4xf64>, tensor<8xf64>
  return %22, %23 : tensor<8xf64>, tensor<8xf64>
}
// CHECK-LABEL:   func.func @fold_insert_extract_two_results(
// CHECK-SAME:      %[[VAL_0:[a-zA-Z0-9_]*]]: tensor<8xf64>,
// CHECK-SAME:      %[[VAL_1:[a-zA-Z0-9_]*]]: tensor<8xf64>,
// CHECK-SAME:      %[[VAL_2:[a-zA-Z0-9_]*]]: tensor<8xf64>,
// CHECK-SAME:      %[[VAL_3:[a-zA-Z0-9_]*]]: tensor<8xf64>,
// CHECK-SAME:      %[[VAL_4:[a-zA-Z0-9_]*]]: tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>) {

// CHECK-DAG:   %[[C0_F32:.*]] = arith.constant 0.000000e+00 : f64
// CHECK-DAG:   %[[C0_VEC:.*]] = arith.constant dense<0.000000e+00> : vector<4xf64>
// CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:   %[[C4:.*]] = arith.constant 4 : index
// CHECK-DAG:   %[[VAL_0_VEC:.*]] = vector.transfer_read %[[VAL_0]]
// CHECK-DAG:   %[[VAL_1_VEC:.*]] = vector.transfer_read %[[VAL_1]]
// CHECK-DAG:   %[[VAL_2_VEC:.*]] = vector.transfer_read %[[VAL_2]]

// CHECK:   %[[FOR:.*]] = scf.for %[[I:.*]] = %[[C0]] to %[[C4]] step %[[C1]]
// CHECK-SAME:   iter_args(%[[INIT:.*]] = %[[C0_VEC]]) -> (vector<4xf64>) {

// CHECK:     %[[VEC_0_ELEM:.*]] = vector.extract %[[VAL_0_VEC]][%[[I]]]
// CHECK:     %[[VEC_1_ELEM:.*]] = vector.extract %[[VAL_1_VEC]][%[[I]]]
// CHECK:     %[[ADD:.*]] = arith.addf %[[VEC_0_ELEM]], %[[VEC_1_ELEM]] : f64
// CHECK:     %[[INSERT:.*]] = vector.insert %[[ADD]], %[[INIT]] [%[[I]]]
// CHECK:     scf.yield %[[INSERT]] : vector<4xf64>
// CHECK:   }
// CHECK:   %[[RES0:.*]] = vector.transfer_write %[[FOR]], %[[VAL_3]][%[[C0]]]
// CHECK:   %[[RES1:.*]] = vector.transfer_write %[[VAL_2_VEC]], %[[VAL_4]][%[[C0]]]
// CHECK:   return %[[RES0]], %[[RES1]] : tensor<8xf64>, tensor<8xf64>
// CHECK: }

// -----

func.func @avoid_folding_small_tensors(%arg0: tensor<2xi4>, %arg1: tensor<2xi4>)
    -> tensor<2xi4> {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %0 = scf.for %arg2 = %c0 to %c2 step %c1 iter_args(%arg3 = %arg1)
      -> (tensor<2xi4>) {
    %extracted = tensor.extract %arg0[%arg2] : tensor<2xi4>
    %inserted = tensor.insert %extracted into %arg3[%arg2] : tensor<2xi4>
    scf.yield %inserted : tensor<2xi4>
  }
  return %0 : tensor<2xi4>
}
// CHECK-LABEL: func.func @avoid_folding_small_tensors
// CHECK:         scf.for

// -----

#map = #xla.indexing_map<"(d0)[s0] -> (d0 * 32 + s0),"
  "domain: d0 in [0, 31], s0 in [0, 31]">
func.func @vectorize_i4_x32(%arg0: tensor<1024xi4>) -> (i4) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c32_outer = arith.constant 32 : index
  %cst = arith.constant 0 : i4
  %outer = scf.for %i = %c0 to %c32_outer step %c1 iter_args(%iter = %cst) -> i4 {
    %inner = scf.for %j = %c0 to %c32 step %c1 iter_args(%iter1 = %iter) -> i4 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<1024xi4>
      %added = arith.addi %iter1, %extracted : i4
      scf.yield %added : i4
    }
    scf.yield %inner : i4
  }
  return %outer : i4
}
// CHECK: #[[$MAP:.*]] = #xla.indexing_map<"(d0) -> (d0 * 32), domain: d0 in [0, 31]">
// CHECK-LABEL: @vectorize_i4_x32
// CHECK-SAME:     (%[[ARG0:.*]]: tensor
// CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:   %[[C32:.*]] = arith.constant 32 : index
// CHECK:       scf.for %[[I:.*]] = %[[C0]] to %[[C32]] step %[[C1]] iter_args(%[[ITER:.*]] =
// CHECK:         %[[BASE:.*]] = xla.apply_indexing #[[$MAP]](%[[I]])
// CHECK-NEXT:    %[[V:.*]] = vector.transfer_read %[[ARG0]][%[[BASE]]]
// CHECK-NEXT:    scf.for %[[J:.*]] = %[[C0]]
// CHECK-NEXT:      vector.extract %[[V]][%[[J]]]
// CHECK-NEXT:      addi

// Sub-byte (i4) loads are packed and cannot be vectorized on oneAPI, so the
// loop must remain scalar with no vector.transfer_read.
// CHECK-ONEAPI-LABEL: @vectorize_i4_x32
// CHECK-ONEAPI-NOT:   vector.transfer_read
// CHECK-ONEAPI:       tensor.extract

// -----

#map = #xla.indexing_map<"(d0)[s0] -> (d0 * 16 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 15]">
func.func @too_many_bits_for_vectorize(%arg0: tensor<1024xf32>) -> (f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.0 : f32
  %outer = scf.for %i = %c0 to %c64 step %c1 iter_args(%iter = %cst) -> f32 {
    %inner = scf.for %j = %c0 to %c16 step %c1 iter_args(%iter1 = %iter) -> f32 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<1024xf32>
      %added = arith.addf %iter1, %extracted : f32
      scf.yield %added : f32
    }
    scf.yield %inner : f32
  }
  return %outer : f32
}
// CHECK-LABEL: @too_many_bits_for_vectorize
// CHECK-NOT: vector.transfer_read

// -----

#map = #xla.indexing_map<"(d0)[s0] -> (d0 * 2 + s0),"
  "domain: d0 in [0, 63], s0 in [0, 1]">
func.func @too_few_bits_for_vectorize(%arg0: tensor<128xi2>) -> (i2) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0 : i2
  %outer = scf.for %i = %c0 to %c64 step %c1 iter_args(%iter = %cst) -> i2 {
    %inner = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter1 = %iter) -> i2 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<128xi2>
      %added = arith.addi %iter1, %extracted : i2
      scf.yield %added : i2
    }
    scf.yield %inner : i2
  }
  return %outer : i2
}
// CHECK-LABEL: @too_few_bits_for_vectorize
// CHECK-NOT: vector.transfer_read

// -----

// Tests with an intermediate arith.andi between the extract and
// the sub-byte trunc. InstCombine can sink the truncation through the andi, so
// the transitive walk must still disable vectorization on oneAPI.
#map = #xla.indexing_map<"(d0)[s0] -> (d0 * 32 + s0),"
  "domain: d0 in [0, 31], s0 in [0, 31]">
func.func @no_vectorize_trunc_through_intermediate_op(%arg0: tensor<1024xi8>)
    -> (i2) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %mask = arith.constant 3 : i8
  %cst = arith.constant 0 : i2
  %outer = scf.for %i = %c0 to %c32 step %c1 iter_args(%iter = %cst) -> i2 {
    %inner = scf.for %j = %c0 to %c32 step %c1 iter_args(%iter1 = %iter) -> i2 {
      %idx = xla.apply_indexing #map(%i)[%j]
      %extracted = tensor.extract %arg0[%idx] : tensor<1024xi8>
      %masked = arith.andi %extracted, %mask : i8
      %trunc = arith.trunci %masked : i8 to i2
      %added = arith.addi %iter1, %trunc : i2
      scf.yield %added : i2
    }
    scf.yield %inner : i2
  }
  return %outer : i2
}
// CHECK-LABEL: @no_vectorize_trunc_through_intermediate_op
// CHECK:       vector.transfer_read
// CHECK-ONEAPI-LABEL: @no_vectorize_trunc_through_intermediate_op
// CHECK-ONEAPI-NOT:   vector.transfer_read
// CHECK-ONEAPI:       tensor.extract

// -----

func.func @no_fold_mismatched_vector_size(
    %src: vector<4xf32>, %dst: tensor<16xf32>) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %out = scf.for %j = %c0 to %c2 step %c1 iter_args(%iter = %dst) -> tensor<16xf32> {
    %elem = vector.extract %src[%j] : f32 from vector<4xf32>
    %ins = tensor.insert %elem into %iter[%j] : tensor<16xf32>
    scf.yield %ins : tensor<16xf32>
  }
  return %out : tensor<16xf32>
}
// CHECK-LABEL: @no_fold_mismatched_vector_size
// CHECK: scf.for {{.*}} -> (vector<2xf32>)
// CHECK: vector.transfer_write {{.*}} : vector<2xf32>, tensor<16xf32>
// CHECK-NOT: vector.transfer_write {{.*}} : vector<4xf32>

// -----

// 3D 320x800x3 mixed-radix expression with pre-simplified floordiv-600 quotient
// (b/476977631): folds to zero-division aligned base d0 * 4 + d1 * 512.
#map_3d = #xla.indexing_map<
  "(d0, d1)[s0] -> ((((d0 * 4 + d1 * 512 + s0) floordiv 3) mod 800) * 3 +"
  " (((d1 * 128 + d0) floordiv 600) mod 320) * 2400 +"
  " (d0 * 4 + d1 * 512 + s0) mod 3),"
  "domain: d0 in [0, 127], d1 in [0, 1499], s0 in [0, 3]">
func.func @mixed_radix_3d_presimplified(
    %arg0: tensor<768000xi8>, %d0: index, %d1: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %init = arith.constant 0 : i8
  %res = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %init) -> i8 {
    %idx = xla.apply_indexing #map_3d(%d0, %d1)[%j]
    %val = tensor.extract %arg0[%idx] : tensor<768000xi8>
    %sum = arith.addi %acc, %val : i8
    scf.yield %sum : i8
  }
  return %res : i8
}
// CHECK: #[[$MAP3D:.*]] = #xla.indexing_map<"(d0, d1) -> (d0 * 4 + d1 * 512), domain: d0 in [0, 127], d1 in [0, 1499]">
// CHECK-LABEL: @mixed_radix_3d_presimplified
// CHECK-SAME:     (%[[ARG0:.*]]: tensor<768000xi8>, %[[D0:.*]]: index, %[[D1:.*]]: index)
// CHECK:       %[[BASE:.*]] = xla.apply_indexing #[[$MAP3D]](%[[D0]], %[[D1]])
// CHECK-NEXT:  vector.transfer_read %[[ARG0]][%[[BASE]]], {{.*}} : tensor<768000xi8>, vector<4xi8>

// -----

// 3D 10x8x3 mixed-radix expression with pre-simplified scale = 8 > V = 4.
#map_scale8 = #xla.indexing_map<
  "(d0)[s0] -> ((((d0 * 8 + s0) floordiv 3) mod 8) * 3 +"
  " ((d0 floordiv 3) mod 10) * 24 + (d0 * 8 + s0) mod 3),"
  "domain: d0 in [0, 29], s0 in [0, 3]">
func.func @mixed_radix_presimplified_wider_scale(
    %arg0: tensor<240xi8>, %d0: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %init = arith.constant 0 : i8
  %res = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %init) -> i8 {
    %idx = xla.apply_indexing #map_scale8(%d0)[%j]
    %val = tensor.extract %arg0[%idx] : tensor<240xi8>
    %sum = arith.addi %acc, %val : i8
    scf.yield %sum : i8
  }
  return %res : i8
}
// CHECK: #[[$MAPS8:.*]] = #xla.indexing_map<"(d0) -> (d0 * 8), domain: d0 in [0, 29]">
// CHECK-LABEL: @mixed_radix_presimplified_wider_scale
// CHECK:       %[[BASE:.*]] = xla.apply_indexing #[[$MAPS8]]
// CHECK-NEXT:  vector.transfer_read {{.*}}[%[[BASE]]], {{.*}} : tensor<240xi8>, vector<4xi8>

// -----

// Unfolded multi-result, multi-use ApplyIndexingOp chain for s8[240000,3]
// negate (b/476977631): vectorizes both read and write with one 4-aligned base.
#delin = #xla.indexing_map<
  "(d0, d1)[s0] -> (((d0 * 4 + d1 * 512 + s0) floordiv 3) mod 240000,"
  " (d0 * 4 + d1 * 512 + s0) mod 3),"
  "domain: d0 in [0, 127], d1 in [0, 1406], s0 in [0, 3]">
#lin = #xla.indexing_map<
  "(d0, d1) -> (d0 * 3 + d1), domain: d0 in [0, 239999], d1 in [0, 2]">
func.func @unfolded_chain_s8_240000x3_negate(
    %in: tensor<720000xi8>, %out: tensor<720000xi8>,
    %d0: index, %d1: index) -> tensor<720000xi8> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %zero = arith.constant 0 : i8
  %res = scf.for %j = %c0 to %c4 step %c1
      iter_args(%iter = %out) -> tensor<720000xi8> {
    %coords:2 = xla.apply_indexing #delin(%d0, %d1)[%j]
    %ridx = xla.apply_indexing #lin(%coords#0, %coords#1)
    %val = tensor.extract %in[%ridx] : tensor<720000xi8>
    %neg = arith.subi %zero, %val : i8
    %widx = xla.apply_indexing #lin(%coords#0, %coords#1)
    %ins = tensor.insert %neg into %iter[%widx] : tensor<720000xi8>
    scf.yield %ins : tensor<720000xi8>
  }
  return %res : tensor<720000xi8>
}
// CHECK: #[[$MAP240K:.*]] = #xla.indexing_map<"(d0, d1) -> (((d1 * 128 + d0) mod 180000) * 4), domain: d0 in [0, 127], d1 in [0, 1406]">
// CHECK-LABEL: @unfolded_chain_s8_240000x3_negate
// CHECK-SAME:     (%[[IN:.*]]: tensor<720000xi8>, %[[OUT:.*]]: tensor<720000xi8>, %[[D0:.*]]: index, %[[D1:.*]]: index)
// CHECK:       %[[BASE:.*]] = xla.apply_indexing #[[$MAP240K]](%[[D0]], %[[D1]])
// CHECK:       vector.transfer_read %[[IN]][%[[BASE]]], {{.*}} : tensor<720000xi8>, vector<4xi8>
// CHECK-NOT:   xla.apply_indexing
// CHECK:       vector.transfer_write {{.*}}, %[[OUT]][%[[BASE]]]{{.*}} : vector<4xi8>, tensor<720000xi8>

// -----

// Wrapping 17x3 = 51 is not divisible by 4: must not vectorize even in a
// 4-aligned backing buffer.
#map_wrap51 = #xla.indexing_map<
  "(d0)[s0] -> ((((d0 * 4 + s0) floordiv 3) mod 17) * 3 + (d0 * 4 + s0) mod 3),"
  "domain: d0 in [0, 15], s0 in [0, 3]">
func.func @no_vectorize_wrapping_mixed_radix(
    %arg0: tensor<64xi8>, %d0: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %init = arith.constant 0 : i8
  %res = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %init) -> i8 {
    %idx = xla.apply_indexing #map_wrap51(%d0)[%j]
    %val = tensor.extract %arg0[%idx] : tensor<64xi8>
    %sum = arith.addi %acc, %val : i8
    scf.yield %sum : i8
  }
  return %res : i8
}
// CHECK-LABEL: @no_vectorize_wrapping_mixed_radix
// CHECK-NOT:   vector.transfer_read

// -----

// Split additive constants across a parent ApplyIndexingOp plus kMin/kMax
// remainder alignment.
#split_outer = #xla.indexing_map<"(d0) -> (d0 * 4 + 2), domain: d0 in [0, 14]">
#split_inner = #xla.indexing_map<
  "(d0, d1)[s0] -> (d0 + min(d1 * 4, 8) + max(d1 * 8, 4) + s0 + 2),"
  "domain: d0 in [0, 62], d1 in [0, 3], s0 in [0, 3]">
func.func @split_constant_and_minmax_alignment(
    %arg0: tensor<128xi8>, %d0: index, %d1: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %init = arith.constant 0 : i8
  %off = xla.apply_indexing #split_outer(%d0)
  %res = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %init) -> i8 {
    %idx = xla.apply_indexing #split_inner(%off, %d1)[%j]
    %val = tensor.extract %arg0[%idx] : tensor<128xi8>
    %sum = arith.addi %acc, %val : i8
    scf.yield %sum : i8
  }
  return %res : i8
}
// CHECK-LABEL: @split_constant_and_minmax_alignment
// CHECK:       vector.transfer_read {{.*}} : tensor<128xi8>, vector<4xi8>

// -----

// Overflow-safe alignment on >UINT64_MAX stride products and INT64_MIN offsets,
// and rejection of odd >UINT64_MAX products, iv-dependent divisors, and
// overflowing CanScale constants.
#huge_aligned = #xla.indexing_map<
  "(d0, d1, d2, d3)[s0] -> ("
  "min(d0 * 1099511627776, d1 * 1099511627776) * "
  "min(d2 * 1099511627776, d3 * 1099511627776) + s0),"
  "domain: d0 in [0, 1], d1 in [0, 1], d2 in [0, 1], d3 in [0, 1], s0 in [0, 3]">
#huge_odd = #xla.indexing_map<
  "(d0, d1, d2, d3)[s0] -> ("
  "min(d0 * 1099511627777, d1 * 1099511627777) * "
  "min(d2 * 1099511627777, d3 * 1099511627777) + s0),"
  "domain: d0 in [0, 1], d1 in [0, 1], d2 in [0, 1], d3 in [0, 1], s0 in [0, 3]">
#i64_min = #xla.indexing_map<
  "(d0)[s0] -> (d0 * 4 + s0 - 9223372036854775804),"
  "domain: d0 in [0, 3], s0 in [0, 3]">
#canscale_ovf = #xla.indexing_map<
  "(d0)[s0] -> (((d0 * 4 + s0) mod 15) + ((d0 * 4611686018427387904) floordiv 3) * 15),"
  "domain: d0 in [0, 3], s0 in [0, 3]">
#iv_div = #xla.indexing_map<
  "(d0)[s0] -> (d0 * 4 + s0 + (8 mod (s0 floordiv 4)) * 4),"
  "domain: d0 in [0, 3], s0 in [0, 3]">
func.func @overflow_and_zero_divisor_safety(
    %a: tensor<64xi8>, %b: tensor<64xi8>, %c: tensor<64xi8>, %d: tensor<64xi8>,
    %e: tensor<64xi8>, %d0: index, %d1: index, %d2: index, %d3: index) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %init = arith.constant 0 : i8
  %r = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %init) -> i8 {
    %i0 = xla.apply_indexing #huge_aligned(%d0, %d1, %d2, %d3)[%j]
    %i1 = xla.apply_indexing #huge_odd(%d0, %d1, %d2, %d3)[%j]
    %i2 = xla.apply_indexing #i64_min(%d0)[%j]
    %i3 = xla.apply_indexing #iv_div(%d0)[%j]
    %i4 = xla.apply_indexing #canscale_ovf(%d0)[%j]
    %v0 = tensor.extract %a[%i0] : tensor<64xi8>
    %v1 = tensor.extract %b[%i1] : tensor<64xi8>
    %v2 = tensor.extract %c[%i2] : tensor<64xi8>
    %v3 = tensor.extract %d[%i3] : tensor<64xi8>
    %v4 = tensor.extract %e[%i4] : tensor<64xi8>
    %s0 = arith.addi %acc, %v0 : i8
    %s1 = arith.addi %s0, %v1 : i8
    %s2 = arith.addi %s1, %v2 : i8
    %s3 = arith.addi %s2, %v3 : i8
    %s4 = arith.addi %s3, %v4 : i8
    scf.yield %s4 : i8
  }
  return %r : i8
}
// CHECK-LABEL: @overflow_and_zero_divisor_safety
// CHECK-SAME:     (%[[A:.*]]: tensor<64xi8>, %[[B:.*]]: tensor<64xi8>, %[[C:.*]]: tensor<64xi8>, %[[D:.*]]: tensor<64xi8>, %[[E:.*]]: tensor<64xi8>,
// CHECK-DAG:   vector.transfer_read %[[A]]{{.*}} : tensor<64xi8>, vector<4xi8>
// CHECK-DAG:   vector.transfer_read %[[C]]{{.*}} : tensor<64xi8>, vector<4xi8>
// CHECK-NOT:   vector.transfer_read
// CHECK-DAG:   tensor.extract %[[B]]
// CHECK-DAG:   tensor.extract %[[D]]
// CHECK-DAG:   tensor.extract %[[E]]
