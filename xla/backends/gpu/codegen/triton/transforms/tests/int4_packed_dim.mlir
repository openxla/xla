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
// RUN: xla-opt --split-input-file --int4-to-packed-int4-rewrite --canonicalize %s | FileCheck %s

// CHECK-LABEL: @triton_xla_extract_2d
func.func @triton_xla_extract_2d(%arg0: !tt.ptr<i4>) -> (tensor<16x16xi8>) {
  // CHECK: %[[EXTRACT:.*]] = triton_xla.extract from %arg0
  // CHECK-SAME: as memref<128x8x64xi8, #xtile.layout<[2, 1, 0]>>
  // CHECK-SAME: [0, 0, 0] [16, 1, 8] [1, 1, 1] : tensor<16x8xi8>
  %c0 = arith.constant 0 : index
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<128x8x128xi4, #xtile.layout<[2, 1, 0]>>
      [0, 0, %c0] [16, 1, 16] [1, 1, 1] : tensor<16x16xi4>
  %ext = arith.extsi %extracted_tensor : tensor<16x16xi4> to tensor<16x16xi8>
  // CHECK: %[[SHLI:.*]] = arith.shli %[[EXTRACT]]
  // CHECK: %[[SHRI_LO:.*]] = arith.shrsi %[[SHLI]]
  // CHECK: %[[SHRI_HI:.*]] = arith.shrsi %[[EXTRACT]]
  // CHECK: %[[JOIN:.*]] = tt.join %[[SHRI_LO]], %[[SHRI_HI]]
  // CHECK: %[[RESHAPE:.*]] = tt.reshape %[[JOIN]]
  // CHECK: return %[[RESHAPE]] : tensor<16x16xi8>
  func.return %ext : tensor<16x16xi8>
}

// -----

// CHECK-LABEL: @sitofp_block_arg
func.func @sitofp_block_arg(%arg0: tensor<16xi32>) -> tensor<16xf32> {
  // CHECK: arith.sitofp %arg0 : tensor<16xi32> to tensor<16xf32>
  %0 = arith.sitofp %arg0 : tensor<16xi32> to tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// CHECK-LABEL: @preserve_double_rounding_s64_f64_f32
func.func @preserve_double_rounding_s64_f64_f32(%arg0: tensor<16xi64>) -> tensor<16xf32> {
  // CHECK: %[[F64:.*]] = arith.sitofp %arg0 : tensor<16xi64> to tensor<16xf64>
  // CHECK: %[[F32:.*]] = arith.truncf %[[F64]] : tensor<16xf64> to tensor<16xf32>
  // CHECK: return %[[F32]] : tensor<16xf32>
  %0 = arith.sitofp %arg0 : tensor<16xi64> to tensor<16xf64>
  %1 = arith.truncf %0 : tensor<16xf64> to tensor<16xf32>
  return %1 : tensor<16xf32>
}

// -----

// CHECK-LABEL: @preserve_double_rounding_s32_f32_bf16
func.func @preserve_double_rounding_s32_f32_bf16(%arg0: tensor<16xi32>) -> tensor<16xbf16> {
  // CHECK: %[[F32:.*]] = arith.sitofp %arg0 : tensor<16xi32> to tensor<16xf32>
  // CHECK: %[[BF16:.*]] = arith.truncf %[[F32]] : tensor<16xf32> to tensor<16xbf16>
  // CHECK: return %[[BF16]] : tensor<16xbf16>
  %0 = arith.sitofp %arg0 : tensor<16xi32> to tensor<16xf32>
  %1 = arith.truncf %0 : tensor<16xf32> to tensor<16xbf16>
  return %1 : tensor<16xbf16>
}

// -----

// CHECK-LABEL: @triton_xla_extract_multi_reduced_unit_dims
func.func @triton_xla_extract_multi_reduced_unit_dims(%arg0: !tt.ptr<i4>) -> (tensor<16xi8>) {
  // CHECK: triton_xla.extract from %arg0
  // CHECK-SAME: as memref<1x1x1x1x64x1xi8, #xtile.layout<[5, 4, 3, 2, 1, 0]>>
  // CHECK-SAME: [0, 0, 0, 0, 0, 0] [1, 1, 1, 1, 8, 1] [1, 1, 1, 1, 1, 1] : tensor<8xi8>
  %c0 = arith.constant 0 : index
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<1x1x1x1x128x1xi4, #xtile.layout<[5, 4, 3, 2, 1, 0]>>
      [0, 0, 0, 0, %c0, 0] [1, 1, 1, 1, 16, 1] [1, 1, 1, 1, 1, 1] : tensor<16xi4>
  %ext = arith.extsi %extracted_tensor : tensor<16xi4> to tensor<16xi8>
  func.return %ext : tensor<16xi8>
}
