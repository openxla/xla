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
// RUN: xla-opt %s -triton-xla-lower-xtile -cse | FileCheck %s

// Phase 0 runs on pids [0, 4) and phase 1 on pids [4, 6) with local pid
// pid - 4. -cse dedups the constant 4 shared by both phases.
xtile.entry_func @two_phases(%input: memref<64xf32>, %output: memref<64xf32>,
                             %tile_id: index) {
  xtile.phase <pid_offset = 0, num_pids = 4> {
  ^bb0(%local_pid: index):
    %tile = xtile.extract %input[%local_pid][16][1] : memref<64xf32> -> tensor<16xf32>
    xtile.insert %tile into %output[%local_pid][16][1] : tensor<16xf32> -> memref<64xf32>
  }
  xtile.phase <pid_offset = 4, num_pids = 2> {
  ^bb0(%local_pid: index):
    %tile = xtile.extract %output[%local_pid][32][1] : memref<64xf32> -> tensor<32xf32>
    xtile.insert %tile into %input[%local_pid][32][1] : tensor<32xf32> -> memref<64xf32>
  }
  xtile.return
}

// CHECK-LABEL: func.func @two_phases(
// CHECK-SAME:    %[[IN:.*]]: !tt.ptr<f32>, %[[OUT:.*]]: !tt.ptr<f32>) {
// CHECK-DAG:     %[[C4:.*]] = arith.constant 4 : index
// CHECK-DAG:     %[[C6:.*]] = arith.constant 6 : index
// CHECK-DAG:     %[[PID:.*]] = tt.get_program_id x : i32
// CHECK-DAG:     %[[PID_IDX:.*]] = arith.index_cast %[[PID]] : i32 to index
// CHECK:         %[[IN_RANGE0:.*]] = arith.cmpi slt, %[[PID_IDX]], %[[C4]] : index
// CHECK-NEXT:    scf.if %[[IN_RANGE0]] {
// CHECK-NEXT:      %[[TILE0:.*]] = triton_xla.extract from %[[IN]] as memref<64xf32, #xtile.layout<[0]>> [%[[PID_IDX]]] [16] [1] : tensor<16xf32>
// CHECK-NEXT:      triton_xla.insert %[[TILE0]] into %[[OUT]] as memref<64xf32, #xtile.layout<[0]>> [%[[PID_IDX]]] [16] [1] : tensor<16xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[BELOW_END:.*]] = arith.cmpi slt, %[[PID_IDX]], %[[C6]] : index
// CHECK-NEXT:    %[[AT_OR_ABOVE:.*]] = arith.cmpi sge, %[[PID_IDX]], %[[C4]] : index
// CHECK-NEXT:    %[[IN_RANGE1:.*]] = arith.andi %[[AT_OR_ABOVE]], %[[BELOW_END]] : i1
// CHECK-NEXT:    scf.if %[[IN_RANGE1]] {
// CHECK-NEXT:      %[[LOCAL_PID:.*]] = arith.subi %[[PID_IDX]], %[[C4]] : index
// CHECK-NEXT:      %[[TILE1:.*]] = triton_xla.extract from %[[OUT]] as memref<64xf32, #xtile.layout<[0]>> [%[[LOCAL_PID]]] [32] [1] : tensor<32xf32>
// CHECK-NEXT:      triton_xla.insert %[[TILE1]] into %[[IN]] as memref<64xf32, #xtile.layout<[0]>> [%[[LOCAL_PID]]] [32] [1] : tensor<32xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    return
