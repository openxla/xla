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
// RUN: xla-tpu-ctl-opt %s --split-input-file --verify-roundtrip | FileCheck %s

// CHECK-LABEL: func.func @attention_score_pipeline
func.func @attention_score_pipeline(
    %q: tensor<64x128xbf16>,
    %k: tensor<128x128xbf16>,
    %init: tensor<64x128xbf16>) -> tensor<64x128xbf16> {
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %k_vmem = xla_tpu_ctl.color %k <memory_space = vmem, site = consumer> : tensor<128x128xbf16>
  // CHECK: xla_tpu_ctl.color %arg1 <memory_space = vmem, site = consumer> : tensor<128x128xbf16>
  // CHECK: xla_tpu_ctl.pipeline grid(%{{.*}}) inits(%arg2) <buffering_level = 2> : (tensor<i32>), (tensor<64x128xbf16>) -> (tensor<64x128xbf16>)
  %out = xla_tpu_ctl.pipeline grid(%c4) inits(%init) <buffering_level = 2>
      : (tensor<i32>), (tensor<64x128xbf16>) -> (tensor<64x128xbf16>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<64x128xbf16>):
    %c16 = stablehlo.constant dense<16> : tensor<i32>
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %row = stablehlo.multiply %i, %c16 : tensor<i32>
    // CHECK: xla_tpu_ctl.block_slice %arg0[%{{.*}}, %{{.*}}] sizes = [16, 128] <revisits_tile = false>
    %q_t = xla_tpu_ctl.block_slice %q[%row, %c0] sizes = [16, 128] <revisits_tile = false>
        : (tensor<64x128xbf16>, tensor<i32>, tensor<i32>) -> tensor<16x128xbf16>
    %q_vmem = xla_tpu_ctl.color %q_t <memory_space = vmem, site = producer> : tensor<16x128xbf16>
    // CHECK: xla_tpu_ctl.fusion(%{{.*}}, %{{.*}}) <fusion_group = "qk_exp", scoped_vmem_limit_kib = 512, native_bf16 = true, in_memory_spaces = [#xla_tpu_ctl.memory_space<vmem>, unit]>
    %p = xla_tpu_ctl.fusion(%q_vmem, %k_vmem)
        <fusion_group = "qk_exp",
         scoped_vmem_limit_kib = 512,
         native_bf16 = true,
         in_memory_spaces = [#xla_tpu_ctl.memory_space<vmem>, unit]>
        : (tensor<16x128xbf16>, tensor<128x128xbf16>) -> (tensor<16x128xbf16>) {
    ^bb0(%a: tensor<16x128xbf16>, %b: tensor<128x128xbf16>):
      %d = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
          : (tensor<16x128xbf16>, tensor<128x128xbf16>) -> tensor<16x128xbf16>
      %e = stablehlo.exponential %d : tensor<16x128xbf16>
      xla_tpu_ctl.yield %e : tensor<16x128xbf16>
    }
    // CHECK: xla_tpu_ctl.layout %{{.*}} <layout = <minor_to_major = [1, 0], tiles = [array<i64: 8, 128>, array<i64: 2, 1>]>> : tensor<16x128xbf16>
    %p_laid = xla_tpu_ctl.layout %p
        <layout = <minor_to_major = [1, 0], tiles = [array<i64: 8, 128>, array<i64: 2, 1>]>>
        : tensor<16x128xbf16>
    // CHECK: xla_tpu_ctl.block_update %{{.*}}, %{{.*}}[%{{.*}}, %{{.*}}] : (tensor<64x128xbf16>, tensor<16x128xbf16>, tensor<i32>, tensor<i32>) -> tensor<64x128xbf16>
    %acc2 = xla_tpu_ctl.block_update %acc, %p_laid[%row, %c0]
        : (tensor<64x128xbf16>, tensor<16x128xbf16>, tensor<i32>, tensor<i32>) -> tensor<64x128xbf16>
    xla_tpu_ctl.yield %acc2 : tensor<64x128xbf16>
  }
  return %out : tensor<64x128xbf16>
}

// -----

// CHECK-LABEL: func.func @dynamic_2d_pipeline_all_options
func.func @dynamic_2d_pipeline_all_options(
    %m: tensor<i32>, %n: tensor<i32>,
    %src: tensor<?x128xf32>, %init: tensor<?x128xf32>) -> tensor<?x128xf32> {
  // CHECK: xla_tpu_ctl.pipeline grid(%arg0, %arg1) inits(%arg3)
  // CHECK-SAME: async_pipeliner = false
  // CHECK-SAME: pipeline_loop_carried_dus = true
  // CHECK-SAME: immediate_revisiting = true
  // CHECK-SAME: post_fusion_pipelined = true
  // CHECK-SAME: disable_loop_instr_hoisting = true
  // CHECK-SAME: allow_nested = true
  // CHECK-SAME: scoped_vmem_limit_kib = 1024
  %out = xla_tpu_ctl.pipeline grid(%m, %n) inits(%init)
      <async_pipeliner = false,
       immediate_revisiting = true,
       pipeline_loop_carried_dus = true,
       post_fusion_pipelined = true,
       disable_loop_instr_hoisting = true,
       allow_nested = true,
       scoped_vmem_limit_kib = 1024>
      : (tensor<i32>, tensor<i32>), (tensor<?x128xf32>) -> (tensor<?x128xf32>) {
  ^bb0(%i: tensor<i32>, %j: tensor<i32>, %acc: tensor<?x128xf32>):
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %tile = xla_tpu_ctl.block_slice %src[%c0, %c0] sizes = [16, 128]
        : (tensor<?x128xf32>, tensor<i64>, tensor<i64>) -> tensor<16x128xf32>
    %acc_read = xla_tpu_ctl.color %acc <memory_space = vmem, site = consumer> : tensor<?x128xf32>
    %next = xla_tpu_ctl.block_update %acc_read, %tile[%c0, %c0] <disjoint = false>
        : (tensor<?x128xf32>, tensor<16x128xf32>, tensor<i64>, tensor<i64>) -> tensor<?x128xf32>
    xla_tpu_ctl.yield %next : tensor<?x128xf32>
  }
  return %out : tensor<?x128xf32>
}

// -----

// CHECK-LABEL: func.func @unpipelined_hbm_color_and_zero_carry
func.func @unpipelined_hbm_color_and_zero_carry(%n: tensor<i32>, %x: tensor<16x128xf32>) {
  // CHECK: xla_tpu_ctl.pipeline grid(%arg0) <pipelined = false> : (tensor<i32>)
  xla_tpu_ctl.pipeline grid(%n) <pipelined = false> : (tensor<i32>) {
  ^bb0(%i: tensor<i32>):
    %y = stablehlo.add %x, %x : tensor<16x128xf32>
    // HBM color is allowed when pipelined = false (and not inside a fusion).
    %spill = xla_tpu_ctl.color %y <memory_space = hbm, site = producer> : tensor<16x128xf32>
    xla_tpu_ctl.yield
  }
  return
}

// -----

// CHECK-LABEL: func.func @fusion_all_options_and_free_capture
func.func @fusion_all_options_and_free_capture(
    %x: tensor<16x128xf32>, %bias: tensor<16x128xf32>) -> (tensor<16x128xf32>, tensor<16x128xf32>) {
  %x_smem = xla_tpu_ctl.color %x <memory_space = smem, site = consumer> : tensor<16x128xf32>
  // CHECK: xla_tpu_ctl.fusion(%{{[^)]*}})
  // CHECK-SAME: allow_split = true
  // CHECK-SAME: buffering_level = 2
  // CHECK-SAME: fuse_limit = 8
  // CHECK-SAME: integer = 4
  // CHECK-SAME: in_memory_spaces = [#xla_tpu_ctl.memory_space<smem>]
  %r0, %r1 = xla_tpu_ctl.fusion(%x_smem)
      <allow_split = true,
       buffering_level = 2,
       fuse_limit = 8,
       integer = 4,
       in_memory_spaces = [#xla_tpu_ctl.memory_space<smem>]>
      {xla.test_marker = "ok"}
      : (tensor<16x128xf32>) -> (tensor<16x128xf32>, tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>):
    // %bias is captured directly from the enclosing function.
    %sum = stablehlo.add %a, %bias : tensor<16x128xf32>
    %neg = stablehlo.negate %sum : tensor<16x128xf32>
    xla_tpu_ctl.yield %sum, %neg : tensor<16x128xf32>, tensor<16x128xf32>
  }
  return %r0, %r1 : tensor<16x128xf32>, tensor<16x128xf32>
}

// -----

// CHECK-LABEL: func.func @top_level_color_and_layout_variants
func.func @top_level_color_and_layout_variants(
    %x: tensor<32x64xf32>, %s: tensor<f32>) -> (tensor<32x64xf32>, tensor<f32>) {
  // CHECK: xla_tpu_ctl.color %arg0 <memory_space = hbm, site = producer>
  %c0 = xla_tpu_ctl.color %x <memory_space = hbm, site = producer> : tensor<32x64xf32>
  // CHECK: xla_tpu_ctl.color %{{.*}} <memory_space = hbm, site = consumer>
  %c1 = xla_tpu_ctl.color %c0 <memory_space = hbm, site = consumer> : tensor<32x64xf32>
  // CHECK: xla_tpu_ctl.layout %{{.*}} <layout = <minor_to_major = [0, 1]>> : tensor<32x64xf32>
  %l0 = xla_tpu_ctl.layout %c1 <layout = <minor_to_major = [0, 1]>> : tensor<32x64xf32>
  // CHECK: xla_tpu_ctl.layout %arg1 <layout = <minor_to_major = []>> : tensor<f32>
  %l1 = xla_tpu_ctl.layout %s <layout = <minor_to_major = []>> : tensor<f32>
  return %l0, %l1 : tensor<32x64xf32>, tensor<f32>
}

// -----

// CHECK-LABEL: func.func @window_config_on_dot_general
func.func @window_config_on_dot_general(
    %p: tensor<8x128x256xbf16>,
    %v: tensor<8x256x128xbf16>) -> tensor<8x128x128xf32> {
  %pv = stablehlo.dot_general %p, %v,
      batching_dims = [0] x [0], contracting_dims = [2] x [1]
      : (tensor<8x128x256xbf16>, tensor<8x256x128xbf16>) -> tensor<8x128x128xf32>
  // CHECK: xla_tpu_ctl.window_config %{{.*}} <output_window_bounds = [1, 2, 1], kernel_window_bounds = [1, 2, 2]> : tensor<8x128x128xf32>
  %w = xla_tpu_ctl.window_config %pv
      <output_window_bounds = [1, 2, 1],
       kernel_window_bounds = [1, 2, 2]>
      : tensor<8x128x128xf32>
  return %w : tensor<8x128x128xf32>
}

// -----

// CHECK-LABEL: func.func @fusion_group_uniqueness_valid
func.func @fusion_group_uniqueness_valid(%x: tensor<16xf32>) -> tensor<16xf32> {
  // Splittable fusions may share an explicit fusion_group.
  // CHECK: xla_tpu_ctl.fusion(%arg0) <allow_split = true, fusion_group = "shared">
  %0 = xla_tpu_ctl.fusion(%x) <allow_split = true, fusion_group = "shared">
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  // CHECK: xla_tpu_ctl.fusion(%{{.*}}) <allow_split = true, fusion_group = "shared">
  %1 = xla_tpu_ctl.fusion(%0) <allow_split = true, fusion_group = "shared">
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  // A non splittable fusion and a splittable fusion emit separate attributes.
  // CHECK: xla_tpu_ctl.fusion(%{{.*}}) <fusion_group = "mixed">
  %2 = xla_tpu_ctl.fusion(%1) <allow_split = false, fusion_group = "mixed">
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  // CHECK: xla_tpu_ctl.fusion(%{{.*}}) <allow_split = true, fusion_group = "mixed">
  %3 = xla_tpu_ctl.fusion(%2) <allow_split = true, fusion_group = "mixed">
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  // Distinct explicit names and omitted names are allowed on MUST_FUSE fusions.
  // CHECK: xla_tpu_ctl.fusion(%{{.*}}) <fusion_group = "other">
  %4 = xla_tpu_ctl.fusion(%3) <allow_split = false, fusion_group = "other">
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  // CHECK: xla_tpu_ctl.fusion(%{{.*}}) : (tensor<16xf32>) -> (tensor<16xf32>)
  %5 = xla_tpu_ctl.fusion(%4) : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  return %5 : tensor<16xf32>
}
