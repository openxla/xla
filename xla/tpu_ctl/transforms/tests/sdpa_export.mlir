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
// RUN: xla-tpu-ctl-opt %s --xla-tpu-ctl-export-to-stablehlo | FileCheck %s

// Realistic tiled online softmax SDPA fixtures covering both static MUST_FUSE
// and Track 1 converged dynamic unmasked/masked KV pipelines with MAXIMAL_FUSE
// split fusions, window_config, optimization_barrier, (0, 2, 1) BF16 layout
// tiling, disable_loop_instr_hoisting, block_slice, block_update, and VMEM
// coloring.

// CHECK-LABEL: func.func @sdpa_static
// CHECK: stablehlo.while
// CHECK:   stablehlo.dynamic_slice %arg0, {{.*}} sizes = [64, 64] {mhlo.frontend_attributes = {xla_while_loop_async_immediate_revisiting = "false"}}
// CHECK:   stablehlo.custom_call @xla_color_prev_output_vmem
// CHECK:   stablehlo.while{{.*}} attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_while_loop_async_immediate_revisiting = "false", xla_while_loop_async_pipelining_levels = "2"}}
// CHECK-NEXT: cond {
// CHECK-NEXT:   stablehlo.constant dense<4> : tensor<i32>
// CHECK-NEXT:   stablehlo.compare LT
// CHECK-NEXT:   stablehlo.return
// CHECK-NEXT: } do {
// CHECK:        stablehlo.dynamic_slice %arg1, {{.*}} sizes = [64, 64] {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "512", xla_while_loop_async_immediate_revisiting = "false"}}
// CHECK:        stablehlo.dynamic_slice %arg2, {{.*}} sizes = [64, 64] {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "512", xla_while_loop_async_immediate_revisiting = "false"}}
// CHECK:        stablehlo.custom_call @xla_color_next_input_vmem
// CHECK:        func.call @xla_tpu_ctl_fusion_0({{.*}}) {mhlo.frontend_attributes = {_xla_tpu_native_bf16 = "true", scoped_vmem_limit_kib = "512"}}
// CHECK:        func.call @xla_tpu_ctl_fusion_1({{.*}}) {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "256"}}
// CHECK:      }
// CHECK:   stablehlo.dynamic_update_slice {{.*}} {mhlo.frontend_attributes = {ColorInputToHBM = "false", xla_disjoint_read_write_regions = "true"}}
// CHECK: return
func.func @sdpa_static(
    %q: tensor<128x64xbf16>,
    %k: tensor<256x64xbf16>,
    %v: tensor<256x64xbf16>,
    %o_init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %num_q = stablehlo.constant dense<2> : tensor<i32>
  %num_kv = stablehlo.constant dense<4> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c64 = stablehlo.constant dense<64> : tensor<i32>
  %scale = stablehlo.constant dense<0.125> : tensor<64x64xf32>
  %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<64x1xf32>
  %zeros_acc = stablehlo.constant dense<0.0> : tensor<64x64xf32>
  %zeros_l = stablehlo.constant dense<0.0> : tensor<64x1xf32>

  %out = xla_tpu_ctl.pipeline grid(%num_q) inits(%o_init) <buffering_level = 2>
      : (tensor<i32>), (tensor<128x64xf32>) -> (tensor<128x64xf32>) {
  ^bb0(%qi: tensor<i32>, %o_carry: tensor<128x64xf32>):
    %q_row = stablehlo.multiply %qi, %c64 : tensor<i32>
    %q_tile = xla_tpu_ctl.block_slice %q[%q_row, %c0] sizes = [64, 64] <revisits_tile = false>
        : (tensor<128x64xbf16>, tensor<i32>, tensor<i32>) -> tensor<64x64xbf16>
    %q_vmem = xla_tpu_ctl.color %q_tile <memory_space = vmem, site = producer> : tensor<64x64xbf16>

    %acc_f, %m_f, %l_f = xla_tpu_ctl.pipeline grid(%num_kv) inits(%zeros_acc, %neg_inf, %zeros_l)
        <buffering_level = 2, immediate_revisiting = false, scoped_vmem_limit_kib = 512>
        : (tensor<i32>), (tensor<64x64xf32>, tensor<64x1xf32>, tensor<64x1xf32>)
        -> (tensor<64x64xf32>, tensor<64x1xf32>, tensor<64x1xf32>) {
    ^bb0(%ki: tensor<i32>, %acc: tensor<64x64xf32>, %m: tensor<64x1xf32>, %l: tensor<64x1xf32>):
      %k_row = stablehlo.multiply %ki, %c64 : tensor<i32>
      %k_tile = xla_tpu_ctl.block_slice %k[%k_row, %c0] sizes = [64, 64] <revisits_tile = false>
          : (tensor<256x64xbf16>, tensor<i32>, tensor<i32>) -> tensor<64x64xbf16>
      %v_tile = xla_tpu_ctl.block_slice %v[%k_row, %c0] sizes = [64, 64] <revisits_tile = false>
          : (tensor<256x64xbf16>, tensor<i32>, tensor<i32>) -> tensor<64x64xbf16>

      %p_bf16, %alpha, %m_new, %l_new = xla_tpu_ctl.fusion(%q_vmem, %k_tile, %m, %l)
          <allow_split = false,
           native_bf16 = true,
           in_memory_spaces = [#xla_tpu_ctl.memory_space<vmem>, #xla_tpu_ctl.memory_space<vmem>, unit, unit]>
          : (tensor<64x64xbf16>, tensor<64x64xbf16>, tensor<64x1xf32>, tensor<64x1xf32>)
          -> (tensor<64x64xbf16>, tensor<64x1xf32>, tensor<64x1xf32>, tensor<64x1xf32>) {
      ^bb0(%qa: tensor<64x64xbf16>, %ka: tensor<64x64xbf16>, %ma: tensor<64x1xf32>, %la: tensor<64x1xf32>):
        %s_raw = stablehlo.dot_general %qa, %ka, contracting_dims = [1] x [1]
            : (tensor<64x64xbf16>, tensor<64x64xbf16>) -> tensor<64x64xf32>
        %s = stablehlo.multiply %s_raw, %scale : tensor<64x64xf32>
        %init_max = stablehlo.constant dense<0xFF800000> : tensor<f32>
        %rm = stablehlo.reduce(%s init: %init_max) applies stablehlo.maximum across dimensions = [1]
            : (tensor<64x64xf32>, tensor<f32>) -> tensor<64xf32>
        %rm_2d = stablehlo.reshape %rm : (tensor<64xf32>) -> tensor<64x1xf32>
        %mn = stablehlo.maximum %ma, %rm_2d : tensor<64x1xf32>
        %mn_b = stablehlo.broadcast_in_dim %mn, dims = [0, 1] : (tensor<64x1xf32>) -> tensor<64x64xf32>
        %diff = stablehlo.subtract %s, %mn_b : tensor<64x64xf32>
        %p = stablehlo.exponential %diff : tensor<64x64xf32>
        %md = stablehlo.subtract %ma, %mn : tensor<64x1xf32>
        %al = stablehlo.exponential %md : tensor<64x1xf32>
        %init_sum = stablehlo.constant dense<0.0> : tensor<f32>
        %rs = stablehlo.reduce(%p init: %init_sum) applies stablehlo.add across dimensions = [1]
            : (tensor<64x64xf32>, tensor<f32>) -> tensor<64xf32>
        %rs_2d = stablehlo.reshape %rs : (tensor<64xf32>) -> tensor<64x1xf32>
        %la_scaled = stablehlo.multiply %la, %al : tensor<64x1xf32>
        %ln = stablehlo.add %la_scaled, %rs_2d : tensor<64x1xf32>
        %pc = stablehlo.convert %p : (tensor<64x64xf32>) -> tensor<64x64xbf16>
        %pl = xla_tpu_ctl.layout %pc
            <layout = <minor_to_major = [1, 0], tiles = [array<i64: 8, 128>, array<i64: 2, 1>]>>
            : tensor<64x64xbf16>
        xla_tpu_ctl.yield %pl, %al, %mn, %ln
            : tensor<64x64xbf16>, tensor<64x1xf32>, tensor<64x1xf32>, tensor<64x1xf32>
      }

      %acc_new = xla_tpu_ctl.fusion(%p_bf16, %v_tile, %acc, %alpha)
          <allow_split = false, scoped_vmem_limit_kib = 256>
          : (tensor<64x64xbf16>, tensor<64x64xbf16>, tensor<64x64xf32>, tensor<64x1xf32>)
          -> (tensor<64x64xf32>) {
      ^bb0(%pa: tensor<64x64xbf16>, %va: tensor<64x64xbf16>, %acca: tensor<64x64xf32>, %ala: tensor<64x1xf32>):
        %pv = stablehlo.dot_general %pa, %va, contracting_dims = [1] x [0]
            : (tensor<64x64xbf16>, tensor<64x64xbf16>) -> tensor<64x64xf32>
        %ala_b = stablehlo.broadcast_in_dim %ala, dims = [0, 1] : (tensor<64x1xf32>) -> tensor<64x64xf32>
        %acc_s = stablehlo.multiply %acca, %ala_b : tensor<64x64xf32>
        %an = stablehlo.add %acc_s, %pv : tensor<64x64xf32>
        xla_tpu_ctl.yield %an : tensor<64x64xf32>
      }

      xla_tpu_ctl.yield %acc_new, %m_new, %l_new
          : tensor<64x64xf32>, tensor<64x1xf32>, tensor<64x1xf32>
    }

    %l_b = stablehlo.broadcast_in_dim %l_f, dims = [0, 1] : (tensor<64x1xf32>) -> tensor<64x64xf32>
    %o_tile = stablehlo.divide %acc_f, %l_b : tensor<64x64xf32>
    %o_next = xla_tpu_ctl.block_update %o_carry, %o_tile[%q_row, %c0]
        : (tensor<128x64xf32>, tensor<64x64xf32>, tensor<i32>, tensor<i32>) -> tensor<128x64xf32>
    xla_tpu_ctl.yield %o_next : tensor<128x64xf32>
  }
  return %out : tensor<128x64xf32>
}

// CHECK-LABEL: func.func @sdpa_nori_converged
// Outer Q loop sets allow_nested = true and omits scoped_vmem_limit_kib, so it
// pipelines at level 1 without adding ColorInputToHBM or scoped_vmem_limit_kib
// to its outer dynamic_slice and dynamic_update_slice.
// CHECK: stablehlo.while(%[[QI:.*]] = %{{.*}}, %[[OC:.*]] = %arg3, %[[QN:.*]] = %arg4) : tensor<i32>, tensor<8x256x128xf32>, tensor<i32> attributes {mhlo.frontend_attributes = {_xla_disable_loop_instr_hoisting = "true", xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "1"}}
// CHECK:   stablehlo.dynamic_slice %arg0, {{.*}} sizes = [8, 128, 128] {mhlo.frontend_attributes = {xla_while_loop_async_immediate_revisiting = "false"}}
// CHECK:   stablehlo.custom_call @xla_color_next_input_vmem({{.*}}) {api_version = 2 : i32, backend_config = "", mhlo.frontend_attributes = {xla_coloring_hint = "true"}}
// Unmasked KV loop: buffering_level = 2, disable_loop_instr_hoisting = true.
// CHECK:   stablehlo.while(%[[KI:.*]] = %{{.*}}, %[[AC:.*]] = %{{.*}}, %[[MC:.*]] = %{{.*}}, %[[LC:.*]] = %{{.*}}, %[[KN:.*]] = %arg5) : tensor<i32>, tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>, tensor<i32> attributes {mhlo.frontend_attributes = {_xla_disable_loop_instr_hoisting = "true", xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "2"}}
// CHECK-NEXT: cond {
// CHECK-NEXT:   %[[CMP0:.*]] = stablehlo.compare LT, %[[KI]], %[[KN]]
// CHECK-NEXT:   stablehlo.return %[[CMP0]]
// CHECK-NEXT: } do {
// CHECK:        stablehlo.dynamic_slice %arg1, {{.*}} sizes = [8, 256, 128] {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "65536", xla_while_loop_async_immediate_revisiting = "false"}}
// CHECK:        stablehlo.dynamic_slice %arg2, {{.*}} sizes = [8, 256, 128] {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "65536", xla_while_loop_async_immediate_revisiting = "false"}}
// CHECK:        func.call @xla_tpu_ctl_fusion_2({{.*}}) {mhlo.frontend_attributes = {buffering_level = "3", scoped_vmem_limit_kib = "65536"}}
// CHECK:        stablehlo.optimization_barrier
// CHECK:        func.call @xla_tpu_ctl_fusion_3({{.*}}) {mhlo.frontend_attributes = {buffering_level = "3", scoped_vmem_limit_kib = "65536"}}
// CHECK:      }
// Masked KV loop: buffering_level = 1, disable_loop_instr_hoisting = true.
// CHECK:   stablehlo.while(%[[MKI:.*]] = %{{.*}}, %[[MAC:.*]] = %{{.*}}, %[[MMC:.*]] = %{{.*}}, %[[MLC:.*]] = %{{.*}}, %[[MKN:.*]] = %arg6) : tensor<i32>, tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>, tensor<i32> attributes {mhlo.frontend_attributes = {_xla_disable_loop_instr_hoisting = "true", xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "1"}}
// CHECK-NEXT: cond {
// CHECK-NEXT:   %[[CMP1:.*]] = stablehlo.compare LT, %[[MKI]], %[[MKN]]
// CHECK-NEXT:   stablehlo.return %[[CMP1]]
// CHECK-NEXT: } do {
// CHECK:        func.call @xla_tpu_ctl_fusion_4({{.*}}) {mhlo.frontend_attributes = {buffering_level = "3", scoped_vmem_limit_kib = "65536"}}
// CHECK:        stablehlo.optimization_barrier
// CHECK:        func.call @xla_tpu_ctl_fusion_5({{.*}}) {mhlo.frontend_attributes = {buffering_level = "3", scoped_vmem_limit_kib = "65536"}}
// CHECK:      }
// CHECK:   stablehlo.dynamic_update_slice {{.*}} {mhlo.frontend_attributes = {xla_disjoint_read_write_regions = "true"}}
// CHECK: return
func.func @sdpa_nori_converged(
    %q: tensor<8x256x128xbf16>,
    %k: tensor<8x512x128xbf16>,
    %v: tensor<8x512x128xbf16>,
    %o_init: tensor<8x256x128xf32>,
    %num_q: tensor<i32>,
    %num_unmasked_kv: tensor<i32>,
    %num_masked_kv: tensor<i32>) -> tensor<8x256x128xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c128 = stablehlo.constant dense<128> : tensor<i32>
  %c256 = stablehlo.constant dense<256> : tensor<i32>
  %scale_bf16 = stablehlo.constant dense<0.08837890625> : tensor<8x128x128xbf16>
  %mask_bias = stablehlo.constant dense<-1.0e+30> : tensor<8x128x256xf32>
  %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<8x128x1xf32>
  %zeros_acc = stablehlo.constant dense<0.0> : tensor<8x128x128xf32>
  %zeros_l = stablehlo.constant dense<0.0> : tensor<8x128x1xf32>

  %out = xla_tpu_ctl.pipeline grid(%num_q) inits(%o_init)
      <buffering_level = 1,
       disable_loop_instr_hoisting = true,
       allow_nested = true>
      : (tensor<i32>), (tensor<8x256x128xf32>) -> (tensor<8x256x128xf32>) {
  ^bb0(%qi: tensor<i32>, %o_carry: tensor<8x256x128xf32>):
    %q_row = stablehlo.multiply %qi, %c128 : tensor<i32>
    %q_tile = xla_tpu_ctl.block_slice %q[%c0, %q_row, %c0] sizes = [8, 128, 128]
        <revisits_tile = false>
        : (tensor<8x256x128xbf16>, tensor<i32>, tensor<i32>, tensor<i32>)
        -> tensor<8x128x128xbf16>
    %q_scaled_raw = stablehlo.multiply %q_tile, %scale_bf16 : tensor<8x128x128xbf16>
    %q_scaled = xla_tpu_ctl.color %q_scaled_raw
        <memory_space = vmem, site = consumer> : tensor<8x128x128xbf16>

    %acc_u, %m_u, %l_u = xla_tpu_ctl.pipeline grid(%num_unmasked_kv)
        inits(%zeros_acc, %neg_inf, %zeros_l)
        <buffering_level = 2,
         disable_loop_instr_hoisting = true,
         scoped_vmem_limit_kib = 65536>
        : (tensor<i32>), (tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>)
        -> (tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>) {
    ^bb0(%ki: tensor<i32>, %acc: tensor<8x128x128xf32>, %m: tensor<8x128x1xf32>, %l: tensor<8x128x1xf32>):
      %k_row = stablehlo.multiply %ki, %c256 : tensor<i32>
      %k_tile = xla_tpu_ctl.block_slice %k[%c0, %k_row, %c0] sizes = [8, 256, 128]
          <revisits_tile = false>
          : (tensor<8x512x128xbf16>, tensor<i32>, tensor<i32>, tensor<i32>)
          -> tensor<8x256x128xbf16>
      %v_tile = xla_tpu_ctl.block_slice %v[%c0, %k_row, %c0] sizes = [8, 256, 128]
          <revisits_tile = false>
          : (tensor<8x512x128xbf16>, tensor<i32>, tensor<i32>, tensor<i32>)
          -> tensor<8x256x128xbf16>

      %scores, %m_block = xla_tpu_ctl.fusion(%q_scaled, %k_tile)
          <allow_split = true,
           fusion_group = "sdpa_qk",
           scoped_vmem_limit_kib = 65536,
           buffering_level = 3>
          : (tensor<8x128x128xbf16>, tensor<8x256x128xbf16>)
          -> (tensor<8x128x256xbf16>, tensor<8x128x1xf32>) {
      ^bb0(%qa: tensor<8x128x128xbf16>, %ka: tensor<8x256x128xbf16>):
        %s_f32 = stablehlo.dot_general %qa, %ka,
            batching_dims = [0] x [0], contracting_dims = [2] x [2]
            : (tensor<8x128x128xbf16>, tensor<8x256x128xbf16>) -> tensor<8x128x256xf32>
        %s_bf16 = stablehlo.convert %s_f32 : (tensor<8x128x256xf32>) -> tensor<8x128x256xbf16>
        %s_laid = xla_tpu_ctl.layout %s_bf16
            <layout = <minor_to_major = [1, 2, 0], tiles = [array<i64: 8, 128>, array<i64: 2, 1>]>>
            : tensor<8x128x256xbf16>
        %init_max = stablehlo.constant dense<0xFF800000> : tensor<f32>
        %rm = stablehlo.reduce(%s_f32 init: %init_max) applies stablehlo.maximum across dimensions = [2]
            : (tensor<8x128x256xf32>, tensor<f32>) -> tensor<8x128xf32>
        %mb = stablehlo.reshape %rm : (tensor<8x128xf32>) -> tensor<8x128x1xf32>
        xla_tpu_ctl.yield %s_laid, %mb : tensor<8x128x256xbf16>, tensor<8x128x1xf32>
      }

      %scores_b, %m_block_b = stablehlo.optimization_barrier %scores, %m_block
          : tensor<8x128x256xbf16>, tensor<8x128x1xf32>

      %acc_new, %m_new, %l_new = xla_tpu_ctl.fusion(%scores_b, %m_block_b, %v_tile, %acc, %m, %l)
          <allow_split = true,
           fusion_group = "sdpa_pv",
           scoped_vmem_limit_kib = 65536,
           buffering_level = 3>
          : (tensor<8x128x256xbf16>, tensor<8x128x1xf32>, tensor<8x256x128xbf16>,
             tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>)
          -> (tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>) {
      ^bb0(%sa: tensor<8x128x256xbf16>, %mba: tensor<8x128x1xf32>, %va: tensor<8x256x128xbf16>,
           %acca: tensor<8x128x128xf32>, %ma: tensor<8x128x1xf32>, %la: tensor<8x128x1xf32>):
        %s_up = stablehlo.convert %sa : (tensor<8x128x256xbf16>) -> tensor<8x128x256xf32>
        %mn = stablehlo.maximum %ma, %mba : tensor<8x128x1xf32>
        %mn_b = stablehlo.broadcast_in_dim %mn, dims = [0, 1, 2]
            : (tensor<8x128x1xf32>) -> tensor<8x128x256xf32>
        %diff = stablehlo.subtract %s_up, %mn_b : tensor<8x128x256xf32>
        %p = stablehlo.exponential %diff : tensor<8x128x256xf32>
        %md = stablehlo.subtract %ma, %mn : tensor<8x128x1xf32>
        %al = stablehlo.exponential %md : tensor<8x128x1xf32>
        %p_bf16 = stablehlo.convert %p : (tensor<8x128x256xf32>) -> tensor<8x128x256xbf16>
        %ones_v = stablehlo.constant dense<1.0> : tensor<8x256x1xbf16>
        %v_aug = stablehlo.concatenate %va, %ones_v, dim = 2
            : (tensor<8x256x128xbf16>, tensor<8x256x1xbf16>) -> tensor<8x256x129xbf16>
        %pv_raw = stablehlo.dot_general %v_aug, %p_bf16,
            batching_dims = [0] x [0], contracting_dims = [1] x [2]
            : (tensor<8x256x129xbf16>, tensor<8x128x256xbf16>) -> tensor<8x129x128xf32>
        %pv = xla_tpu_ctl.window_config %pv_raw
            <output_window_bounds = [1, 17, 1],
             kernel_window_bounds = [1, 17, 2]>
            : tensor<8x129x128xf32>
        %pv_val_t = stablehlo.slice %pv [0:8, 0:128, 0:128]
            : (tensor<8x129x128xf32>) -> tensor<8x128x128xf32>
        %pv_val = stablehlo.transpose %pv_val_t, dims = [0, 2, 1]
            : (tensor<8x128x128xf32>) -> tensor<8x128x128xf32>
        %rs_t = stablehlo.slice %pv [0:8, 128:129, 0:128]
            : (tensor<8x129x128xf32>) -> tensor<8x1x128xf32>
        %rs_3d = stablehlo.transpose %rs_t, dims = [0, 2, 1]
            : (tensor<8x1x128xf32>) -> tensor<8x128x1xf32>
        %la_s = stablehlo.multiply %la, %al : tensor<8x128x1xf32>
        %ln = stablehlo.add %la_s, %rs_3d : tensor<8x128x1xf32>
        %al_b = stablehlo.broadcast_in_dim %al, dims = [0, 1, 2]
            : (tensor<8x128x1xf32>) -> tensor<8x128x128xf32>
        %acc_s = stablehlo.multiply %acca, %al_b : tensor<8x128x128xf32>
        %an = stablehlo.add %acc_s, %pv_val : tensor<8x128x128xf32>
        xla_tpu_ctl.yield %an, %mn, %ln
            : tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>
      }

      xla_tpu_ctl.yield %acc_new, %m_new, %l_new
          : tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>
    }

    %acc_f, %m_f, %l_f = xla_tpu_ctl.pipeline grid(%num_masked_kv)
        inits(%acc_u, %m_u, %l_u)
        <buffering_level = 1,
         disable_loop_instr_hoisting = true,
         scoped_vmem_limit_kib = 65536>
        : (tensor<i32>), (tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>)
        -> (tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>) {
    ^bb0(%mki: tensor<i32>, %acc2: tensor<8x128x128xf32>, %m2: tensor<8x128x1xf32>, %l2: tensor<8x128x1xf32>):
      %k_blk = stablehlo.add %num_unmasked_kv, %mki : tensor<i32>
      %k_row_m = stablehlo.multiply %k_blk, %c256 : tensor<i32>
      %k_tile_m = xla_tpu_ctl.block_slice %k[%c0, %k_row_m, %c0] sizes = [8, 256, 128]
          <revisits_tile = false>
          : (tensor<8x512x128xbf16>, tensor<i32>, tensor<i32>, tensor<i32>)
          -> tensor<8x256x128xbf16>
      %v_tile_m = xla_tpu_ctl.block_slice %v[%c0, %k_row_m, %c0] sizes = [8, 256, 128]
          <revisits_tile = false>
          : (tensor<8x512x128xbf16>, tensor<i32>, tensor<i32>, tensor<i32>)
          -> tensor<8x256x128xbf16>

      %scores_m, %m_block_m = xla_tpu_ctl.fusion(%q_scaled, %k_tile_m)
          <allow_split = true,
           fusion_group = "sdpa_qk",
           scoped_vmem_limit_kib = 65536,
           buffering_level = 3>
          : (tensor<8x128x128xbf16>, tensor<8x256x128xbf16>)
          -> (tensor<8x128x256xbf16>, tensor<8x128x1xf32>) {
      ^bb0(%qa: tensor<8x128x128xbf16>, %ka: tensor<8x256x128xbf16>):
        %s_raw = stablehlo.dot_general %qa, %ka,
            batching_dims = [0] x [0], contracting_dims = [2] x [2]
            : (tensor<8x128x128xbf16>, tensor<8x256x128xbf16>) -> tensor<8x128x256xf32>
        %s_f32 = stablehlo.add %s_raw, %mask_bias : tensor<8x128x256xf32>
        %s_bf16 = stablehlo.convert %s_f32 : (tensor<8x128x256xf32>) -> tensor<8x128x256xbf16>
        %s_laid = xla_tpu_ctl.layout %s_bf16
            <layout = <minor_to_major = [1, 2, 0], tiles = [array<i64: 8, 128>, array<i64: 2, 1>]>>
            : tensor<8x128x256xbf16>
        %init_max = stablehlo.constant dense<0xFF800000> : tensor<f32>
        %rm = stablehlo.reduce(%s_f32 init: %init_max) applies stablehlo.maximum across dimensions = [2]
            : (tensor<8x128x256xf32>, tensor<f32>) -> tensor<8x128xf32>
        %mb = stablehlo.reshape %rm : (tensor<8x128xf32>) -> tensor<8x128x1xf32>
        xla_tpu_ctl.yield %s_laid, %mb : tensor<8x128x256xbf16>, tensor<8x128x1xf32>
      }

      %scores_mb, %m_block_mb = stablehlo.optimization_barrier %scores_m, %m_block_m
          : tensor<8x128x256xbf16>, tensor<8x128x1xf32>

      %acc_m, %m_mn, %l_mn = xla_tpu_ctl.fusion(%scores_mb, %m_block_mb, %v_tile_m, %acc2, %m2, %l2)
          <allow_split = true,
           fusion_group = "sdpa_pv",
           scoped_vmem_limit_kib = 65536,
           buffering_level = 3>
          : (tensor<8x128x256xbf16>, tensor<8x128x1xf32>, tensor<8x256x128xbf16>,
             tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>)
          -> (tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>) {
      ^bb0(%sa: tensor<8x128x256xbf16>, %mba: tensor<8x128x1xf32>, %va: tensor<8x256x128xbf16>,
           %acca: tensor<8x128x128xf32>, %ma: tensor<8x128x1xf32>, %la: tensor<8x128x1xf32>):
        %s_up = stablehlo.convert %sa : (tensor<8x128x256xbf16>) -> tensor<8x128x256xf32>
        %mn = stablehlo.maximum %ma, %mba : tensor<8x128x1xf32>
        %mn_b = stablehlo.broadcast_in_dim %mn, dims = [0, 1, 2]
            : (tensor<8x128x1xf32>) -> tensor<8x128x256xf32>
        %diff = stablehlo.subtract %s_up, %mn_b : tensor<8x128x256xf32>
        %p = stablehlo.exponential %diff : tensor<8x128x256xf32>
        %md = stablehlo.subtract %ma, %mn : tensor<8x128x1xf32>
        %al = stablehlo.exponential %md : tensor<8x128x1xf32>
        %p_bf16 = stablehlo.convert %p : (tensor<8x128x256xf32>) -> tensor<8x128x256xbf16>
        %ones_v = stablehlo.constant dense<1.0> : tensor<8x256x1xbf16>
        %v_aug = stablehlo.concatenate %va, %ones_v, dim = 2
            : (tensor<8x256x128xbf16>, tensor<8x256x1xbf16>) -> tensor<8x256x129xbf16>
        %pv_raw = stablehlo.dot_general %v_aug, %p_bf16,
            batching_dims = [0] x [0], contracting_dims = [1] x [2]
            : (tensor<8x256x129xbf16>, tensor<8x128x256xbf16>) -> tensor<8x129x128xf32>
        %pv = xla_tpu_ctl.window_config %pv_raw
            <output_window_bounds = [1, 17, 1],
             kernel_window_bounds = [1, 17, 2]>
            : tensor<8x129x128xf32>
        %pv_val_t = stablehlo.slice %pv [0:8, 0:128, 0:128]
            : (tensor<8x129x128xf32>) -> tensor<8x128x128xf32>
        %pv_val = stablehlo.transpose %pv_val_t, dims = [0, 2, 1]
            : (tensor<8x128x128xf32>) -> tensor<8x128x128xf32>
        %rs_t = stablehlo.slice %pv [0:8, 128:129, 0:128]
            : (tensor<8x129x128xf32>) -> tensor<8x1x128xf32>
        %rs_3d = stablehlo.transpose %rs_t, dims = [0, 2, 1]
            : (tensor<8x1x128xf32>) -> tensor<8x128x1xf32>
        %la_s = stablehlo.multiply %la, %al : tensor<8x128x1xf32>
        %ln = stablehlo.add %la_s, %rs_3d : tensor<8x128x1xf32>
        %al_b = stablehlo.broadcast_in_dim %al, dims = [0, 1, 2]
            : (tensor<8x128x1xf32>) -> tensor<8x128x128xf32>
        %acc_s = stablehlo.multiply %acca, %al_b : tensor<8x128x128xf32>
        %an = stablehlo.add %acc_s, %pv_val : tensor<8x128x128xf32>
        xla_tpu_ctl.yield %an, %mn, %ln
            : tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>
      }

      xla_tpu_ctl.yield %acc_m, %m_mn, %l_mn
          : tensor<8x128x128xf32>, tensor<8x128x1xf32>, tensor<8x128x1xf32>
    }

    %l_b = stablehlo.broadcast_in_dim %l_f, dims = [0, 1, 2]
        : (tensor<8x128x1xf32>) -> tensor<8x128x128xf32>
    %o_tile = stablehlo.divide %acc_f, %l_b : tensor<8x128x128xf32>
    %o_next = xla_tpu_ctl.block_update %o_carry, %o_tile[%c0, %q_row, %c0]
        <disjoint = true>
        : (tensor<8x256x128xf32>, tensor<8x128x128xf32>, tensor<i32>, tensor<i32>, tensor<i32>)
        -> tensor<8x256x128xf32>
    xla_tpu_ctl.yield %o_next : tensor<8x256x128xf32>
  }
  return %out : tensor<8x256x128xf32>
}

// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_0
// CHECK: stablehlo.dot_general {{.*}} {mhlo.frontend_attributes = {MUST_FUSE = "1"}}
// CHECK: stablehlo.custom_call @LayoutConstraint({{.*}}) {backend_config = "", operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>], result_tilings = {{\[\[}}dense<[8, 128]> : tensor<2xindex>, dense<[2, 1]> : tensor<2xindex>{{\]\]}}}
// CHECK: return
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_1
// CHECK: stablehlo.dot_general {{.*}} {mhlo.frontend_attributes = {MUST_FUSE = "2"}}
// CHECK: return
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_2
// CHECK: stablehlo.dot_general {{.*}} {mhlo.frontend_attributes = {MAXIMAL_FUSE = "sdpa_qk"}}
// CHECK: stablehlo.custom_call @LayoutConstraint({{.*}}) {backend_config = "", operand_layouts = [dense<[0, 1, 2]> : tensor<3xindex>], result_layouts = [dense<[1, 2, 0]> : tensor<3xindex>], result_tilings = {{\[\[}}dense<[8, 128]> : tensor<2xindex>, dense<[2, 1]> : tensor<2xindex>{{\]\]}}}
// CHECK: return
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_3
// CHECK: stablehlo.dot_general {{.*}} {mhlo.frontend_attributes = {MAXIMAL_FUSE = "sdpa_pv", kernel_window_bounds = "1,17,2", output_window_bounds = "1,17,1"}} : (tensor<8x256x129xbf16>, tensor<8x128x256xbf16>) -> tensor<8x129x128xf32>
// CHECK: return
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_4
// CHECK: stablehlo.dot_general {{.*}} {mhlo.frontend_attributes = {MAXIMAL_FUSE = "sdpa_qk"}}
// CHECK: stablehlo.custom_call @LayoutConstraint({{.*}}) {backend_config = "", operand_layouts = [dense<[0, 1, 2]> : tensor<3xindex>], result_layouts = [dense<[1, 2, 0]> : tensor<3xindex>], result_tilings = {{\[\[}}dense<[8, 128]> : tensor<2xindex>, dense<[2, 1]> : tensor<2xindex>{{\]\]}}}
// CHECK: return
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_5
// CHECK: stablehlo.dot_general {{.*}} {mhlo.frontend_attributes = {MAXIMAL_FUSE = "sdpa_pv", kernel_window_bounds = "1,17,2", output_window_bounds = "1,17,1"}} : (tensor<8x256x129xbf16>, tensor<8x128x256xbf16>) -> tensor<8x129x128xf32>
// CHECK: return
// CHECK-NOT: xla_tpu_ctl.
