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
// RUN: emitters_opt %s -split-input-file \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='rocm_compute_capability {gcn_arch_name: \"gfx1250\"}'" \
// RUN: -verify-diagnostics | FileCheck %s

// gfx1250 has workgroup clusters, so a cluster-scoped sync_threads becomes a
// cluster barrier.
func.func @cluster_sync(%arg0: tensor<4xf32>, %val: f32, %idx: index)
    -> tensor<4xf32> {
  %inserted = tensor.insert %val into %arg0[%idx] : tensor<4xf32>
  %synced = xla_gpu.sync_threads scope <cluster> %inserted : tensor<4xf32>
  return %synced : tensor<4xf32>
}
// CHECK-LABEL: @cluster_sync(
// CHECK:         llvm.store
// CHECK:         gpu.barrier scope <cluster>

// -----

// gfx1250 cannot access the LDS of other workgroups in the cluster.
func.func @cluster_dsmem_extract_unsupported(%cta: index, %idx: index) -> f32 {
  %shared = xla_gpu.allocate_shared : tensor<4xf32>
  // expected-error @+1 {{DSMEM accesses are only supported on Hopper+ CUDA GPUs}}
  %ext = xla_gpu.dsmem_extract %shared[%cta, %idx] : tensor<4xf32>
  return %ext : f32
}
