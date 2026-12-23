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
// RUN: xla-opt %s -split-input-file -xtile-lower-to-triton --verify-diagnostics

func.func @topk_output_width(%input: tensor<2x64xf32>) -> (tensor<2x20xf32>, tensor<2x20xi32>) {
  // expected-error @+1 {{requires static, positive power-of-two tile dimensions for Triton lowering}}
  %values, %indices = xtile.topk %input k = 16 : tensor<2x64xf32> -> tensor<2x20xf32>, tensor<2x20xi32>
  return %values, %indices : tensor<2x20xf32>, tensor<2x20xi32>
}

// -----

func.func @topk_input_width(%input: tensor<2x48xf32>) -> (tensor<2x16xf32>, tensor<2x16xi32>) {
  // expected-error @+1 {{requires static, positive power-of-two tile dimensions for Triton lowering}}
  %values, %indices = xtile.topk %input k = 16 : tensor<2x48xf32> -> tensor<2x16xf32>, tensor<2x16xi32>
  return %values, %indices : tensor<2x16xf32>, tensor<2x16xi32>
}

// -----

func.func @topk_leading_dim(%input: tensor<3x64xf32>) -> (tensor<3x16xf32>, tensor<3x16xi32>) {
  // expected-error @+1 {{requires static, positive power-of-two tile dimensions for Triton lowering}}
  %values, %indices = xtile.topk %input k = 16 : tensor<3x64xf32> -> tensor<3x16xf32>, tensor<3x16xi32>
  return %values, %indices : tensor<3x16xf32>, tensor<3x16xi32>
}

// -----

func.func @topk_dynamic_batch(%input: tensor<?x64xf32>) -> (tensor<?x16xf32>, tensor<?x16xi32>) {
  // expected-error @+1 {{requires static, positive power-of-two tile dimensions for Triton lowering}}
  %values, %indices = xtile.topk %input k = 16 : tensor<?x64xf32> -> tensor<?x16xf32>, tensor<?x16xi32>
  return %values, %indices : tensor<?x16xf32>, tensor<?x16xi32>
}

// -----

func.func @topk_empty_batch(%input: tensor<0x64xf32>) -> (tensor<0x16xf32>, tensor<0x16xi32>) {
  // expected-error @+1 {{requires static, positive power-of-two tile dimensions for Triton lowering}}
  %values, %indices = xtile.topk %input k = 16 : tensor<0x64xf32> -> tensor<0x16xf32>, tensor<0x16xi32>
  return %values, %indices : tensor<0x16xf32>, tensor<0x16xi32>
}
