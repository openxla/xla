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
// =============================================================================

// RUN: emitters_opt %s -split-input-file \
// RUN:   -xla-gpu-lower-to-llvm="gpu_compute_capability='rocm_compute_capability {gcn_arch_name: \"gfx1250\"}'" \
// RUN:   | FileCheck %s

// The cluster barrier expects one signal per workgroup, which
// llvm.amdgcn.s.cluster.barrier provides. The fences make memory accesses
// before the barrier visible to the whole cluster after it.
module {
  func.func @cluster_barrier() {
    gpu.barrier scope <cluster>
    return
  }
}

// CHECK-LABEL: llvm.func @cluster_barrier
// CHECK-NEXT:    llvm.fence syncscope("cluster") release
// CHECK-NEXT:    llvm.call_intrinsic "llvm.amdgcn.s.cluster.barrier"() : () -> ()
// CHECK-NEXT:    llvm.fence syncscope("cluster") acquire
// CHECK-NEXT:    llvm.return

// -----

module {
  func.func @workgroup_barrier() {
    gpu.barrier
    return
  }
}

// CHECK-LABEL: llvm.func @workgroup_barrier
// CHECK-NOT:     llvm.amdgcn.s.cluster.barrier
// CHECK:         llvm.return
