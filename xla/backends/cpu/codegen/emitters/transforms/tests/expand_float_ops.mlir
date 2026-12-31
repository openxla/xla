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
// RUN: emitters_opt %s -split-input-file -xla-cpu-expand-float-ops | FileCheck %s

func.func @extend(%input: bf16) -> f32 {
  // CHECK-NOT: arith.extf
  %truncated = arith.extf %input : bf16 to f32
  func.return %truncated : f32
}

// -----

func.func @extend_vector(%input: vector<8xbf16>) -> vector<8xf32> {
  // CHECK-NOT: arith.extf
  %truncated = arith.extf %input : vector<8xbf16> to vector<8xf32>
  func.return %truncated : vector<8xf32>
}

// -----

// CHECK-LABEL: func.func @direct_and_explicit
func.func @direct_and_explicit(%x: vector<8xf64>) -> (vector<8xbf16>, vector<8xbf16>) {
  // CHECK: arith.bitcast {{.*}} : vector<8xf64> to vector<8xi64>
  // CHECK: arith.truncf {{.*}} : vector<8xf64> to vector<8xf32>
  // CHECK: arith.truncf {{.*}} : vector<8xf32> to vector<8xbf16>
  %direct = arith.truncf %x : vector<8xf64> to vector<8xbf16>
  %mid = arith.truncf %x : vector<8xf64> to vector<8xf32>
  %staged = arith.truncf %mid : vector<8xf32> to vector<8xbf16>
  func.return %direct, %staged : vector<8xbf16>, vector<8xbf16>
}

// -----

func.func @wide(%v: vector<4xi32>, %u: i64) -> (vector<4xbf16>, bf16, f32) {
  // CHECK-LABEL: func.func @wide
  // CHECK-NOT: math.ctlz
  // CHECK: arith.sitofp {{.*}} : vector<4xi32> to vector<4xf32>
  // CHECK: arith.bitcast {{.*}} : vector<4xf32> to vector<4xi32>
  // CHECK: arith.bitcast {{.*}} : vector<4xi16> to vector<4xbf16>
  // CHECK-NOT: math.ctlz
  // CHECK: arith.sitofp {{.*}} : i64 to f32
  // CHECK: arith.bitcast {{.*}} : i16 to bf16
  // CHECK: arith.uitofp {{.*}} : i64 to f32
  %0 = arith.sitofp %v : vector<4xi32> to vector<4xbf16>
  %1 = arith.uitofp %u : i64 to bf16
  %2 = arith.uitofp %u : i64 to f32
  return %0, %1, %2 : vector<4xbf16>, bf16, f32
}

// -----

func.func @signed64(%x: vector<8xi64>) -> vector<8xbf16> {
  // CHECK-LABEL: func.func @signed64
  // CHECK: arith.sitofp {{.*}} : vector<8xi64> to vector<8xf32>
  // CHECK: vector.bitcast {{.*}} : vector<8xi32> to vector<16xi16>
  // CHECK: arith.cmpi eq
  // CHECK: vector.reduction <or>
  // CHECK: scf.if
  // CHECK: arith.shrui {{.*}} : vector<8xi64>
  // CHECK: arith.bitcast {{.*}} : vector<8xi16> to vector<8xbf16>
  %r = arith.sitofp %x : vector<8xi64> to vector<8xbf16>
  return %r : vector<8xbf16>
}
