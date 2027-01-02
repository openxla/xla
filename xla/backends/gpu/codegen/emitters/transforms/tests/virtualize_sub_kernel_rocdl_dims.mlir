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
// ROCDL has no grid/block dimension ops for the pass to replace with the
// sub-kernel's own dimensions: `gpu.grid_dim` and `gpu.block_dim` lower to
// `__ockl_*` calls there. Such a call would survive virtualization and report
// the launcher's dimensions, so it is rejected. XLA's emitters only produce
// `gpu.block_id` and `gpu.thread_id`, so this is a guard rather than a live
// code path.
//
// RUN: emitters_opt %s -split-input-file -verify-diagnostics \
// RUN:   -xla-gpu-virtualize-sub-kernel="entry_function_name=sub_kernel expected_num_tensor_args=2 block_dim_x=1 block_dim_y=1 block_dim_z=1 thread_dim_x=64 thread_dim_y=1 thread_dim_z=1 max_threads=256 warp_size=64 is_amd_gpu=true"

module {
  llvm.func @__ockl_get_num_groups(i32) -> i64

  llvm.func @sub_kernel(%arg0: !llvm.ptr, %arg1: !llvm.ptr) attributes {rocdl.kernel, xla.entry} {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    // expected-error @+1 {{Sub-kernel queries grid or block dimensions via __ockl_get_num_groups, which is not supported in horizontal fusion.}}
    %n = llvm.call @__ockl_get_num_groups(%c0) : (i32) -> i64
    llvm.store %n, %arg1 : i64, !llvm.ptr
    llvm.return
  }
}

// -----

// A sub-kernel narrower than the launcher block keeps its workgroup barrier
// unchanged: the launcher's `tid` guard leaves the surplus waves with no work,
// so they terminate and the hardware drops them from the barrier.
module {
  llvm.func @sub_kernel(%arg0: !llvm.ptr, %arg1: !llvm.ptr) attributes {rocdl.kernel, xla.entry} {
    %tx = rocdl.workitem.id.x : i32
    rocdl.barrier
    llvm.store %tx, %arg1 : i32, !llvm.ptr
    llvm.return
  }
}
