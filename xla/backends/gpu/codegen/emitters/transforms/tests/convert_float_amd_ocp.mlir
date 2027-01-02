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
// RUN: emitters_opt %s -split-input-file -xla-gpu-convert-float-amd="gpu_device_info='rocm_compute_capability {gcn_arch_name: \"gfx950\"}'" -canonicalize | FileCheck %s

module {
  func.func @intr_ocp_f8_to_f32(%arg0: f8E4M3FN, %arg1: f8E5M2) -> (f32, f32) {
    %a = arith.extf %arg0 : f8E4M3FN to f32
    %b = arith.extf %arg1 : f8E5M2 to f32
    return %a, %b : f32, f32
  }
}

// CHECK-LABEL: @intr_ocp_f8_to_f32
// CHECK: llvm.call_intrinsic "llvm.amdgcn.cvt.f32.fp8"({{.*}}) {fastmathFlags = #llvm.fastmath<ninf>}
// CHECK-NOT: ninf
// CHECK: llvm.call_intrinsic "llvm.amdgcn.cvt.f32.bf8"({{.*}}) :
// CHECK-NOT: ninf

// -----

module {
  func.func @intr_ocp_2f8_to_f16(%arg0: vector<2xf8E4M3FN>, %arg1: vector<2xf8E5M2>) -> (f16, f16, f16, f16) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %a0 = vector.extract %arg0[%c0] : f8E4M3FN from vector<2xf8E4M3FN>
    %a1 = vector.extract %arg0[%c1] : f8E4M3FN from vector<2xf8E4M3FN>
    %b0 = vector.extract %arg1[%c0] : f8E5M2 from vector<2xf8E5M2>
    %b1 = vector.extract %arg1[%c1] : f8E5M2 from vector<2xf8E5M2>
    %0 = arith.extf %a0 : f8E4M3FN to f16
    %1 = arith.extf %a1 : f8E4M3FN to f16
    %2 = arith.extf %b0 : f8E5M2 to f16
    %3 = arith.extf %b1 : f8E5M2 to f16
    return %0, %1, %2, %3 : f16, f16, f16, f16
  }
}

// CHECK-LABEL: @intr_ocp_2f8_to_f16
// CHECK: llvm.call_intrinsic "llvm.amdgcn.cvt.pk.f32.fp8"({{.*}}) {fastmathFlags = #llvm.fastmath<ninf>}
// CHECK: llvm.call_intrinsic "llvm.amdgcn.cvt.pkrtz"({{.*}}) {fastmathFlags = #llvm.fastmath<ninf>}
// CHECK-NOT: ninf
// CHECK: llvm.call_intrinsic "llvm.amdgcn.cvt.pk.f32.bf8"({{.*}}) :
// CHECK-NOT: ninf
// CHECK: llvm.call_intrinsic "llvm.amdgcn.cvt.pkrtz"({{.*}}) :
// CHECK-NOT: ninf
