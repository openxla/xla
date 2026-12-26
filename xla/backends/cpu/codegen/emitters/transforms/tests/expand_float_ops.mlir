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

func.func @sitofp_i32_to_bf16(%input: i32) -> bf16 {
  // CHECK-LABEL: func.func @sitofp_i32_to_bf16
  // CHECK: arith.sitofp %arg0 : i32 to f64
  // CHECK: arith.truncf {{.*}} : f64 to f32
  // CHECK: arith.andi {{.*}} : i32
  // CHECK: %[[RES:.*]] = arith.truncf {{.*}} : f32 to bf16
  // CHECK: return %[[RES]] : bf16
  %res = arith.sitofp %input : i32 to bf16
  func.return %res : bf16
}

// -----

func.func @uitofp_i32_vector_to_bf16(%input: vector<8xi32>) -> vector<8xbf16> {
  // CHECK-LABEL: func.func @uitofp_i32_vector_to_bf16
  // CHECK: arith.uitofp %arg0 : vector<8xi32> to vector<8xf64>
  // CHECK: arith.truncf {{.*}} : vector<8xf64> to vector<8xf32>
  // CHECK: arith.andi {{.*}} : vector<8xi32>
  // CHECK: %[[RES:.*]] = arith.truncf {{.*}} : vector<8xf32> to vector<8xbf16>
  // CHECK: return %[[RES]] : vector<8xbf16>
  %res = arith.uitofp %input : vector<8xi32> to vector<8xbf16>
  func.return %res : vector<8xbf16>
}

// -----

func.func @sitofp_i64_to_bf16(%input: i64) -> bf16 {
  // CHECK-LABEL: func.func @sitofp_i64_to_bf16
  // CHECK: arith.sitofp %arg0 : i64 to f64
  // CHECK: arith.fptosi {{.*}} : f64 to i64
  // CHECK: arith.andi {{.*}} : i64
  // CHECK: arith.truncf {{.*}} : f64 to f32
  // CHECK: %[[RES:.*]] = arith.truncf {{.*}} : f32 to bf16
  // CHECK: return %[[RES]] : bf16
  %res = arith.sitofp %input : i64 to bf16
  func.return %res : bf16
}
