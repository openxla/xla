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
// RUN: xla-tpu-ctl-opt %s --split-input-file --xla-tpu-ctl-export-to-stablehlo | FileCheck %s

// CHECK-LABEL: func.func @noop_pure_stablehlo
// CHECK-NEXT:    %[[C:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf32>
// CHECK-NEXT:    %[[A:.*]] = stablehlo.add %arg0, %[[C]] : tensor<4xf32>
// CHECK-NEXT:    return %[[A]] : tensor<4xf32>
// CHECK-NOT:     xla_tpu_ctl.
func.func @noop_pure_stablehlo(%arg0: tensor<4xf32>) -> tensor<4xf32> {
  %c = stablehlo.constant dense<1.0> : tensor<4xf32>
  %a = stablehlo.add %arg0, %c : tensor<4xf32>
  return %a : tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @color_all_sites_and_spaces
// CHECK: stablehlo.custom_call @xla_color_prev_output_hbm(%arg0) {api_version = 2 : i32, backend_config = "", mhlo.frontend_attributes = {xla_coloring_hint = "true"}} : (tensor<8x128xf32>) -> tensor<8x128xf32>
// CHECK: stablehlo.custom_call @xla_color_next_input_hbm(%{{.*}}) {api_version = 2 : i32, backend_config = "", mhlo.frontend_attributes = {xla_coloring_hint = "true"}} : (tensor<8x128xf32>) -> tensor<8x128xf32>
// CHECK: stablehlo.custom_call @xla_color_prev_output_vmem(%{{.*}}) {api_version = 2 : i32, backend_config = "", mhlo.frontend_attributes = {xla_coloring_hint = "true"}} : (tensor<8x128xf32>) -> tensor<8x128xf32>
// CHECK: stablehlo.custom_call @xla_color_next_input_vmem(%{{.*}}) {api_version = 2 : i32, backend_config = "", mhlo.frontend_attributes = {xla_coloring_hint = "true"}} : (tensor<8x128xf32>) -> tensor<8x128xf32>
// CHECK: stablehlo.custom_call @xla_color_prev_output_smem(%{{.*}}) {api_version = 2 : i32, backend_config = "", mhlo.frontend_attributes = {xla_coloring_hint = "true"}} : (tensor<8x128xf32>) -> tensor<8x128xf32>
// CHECK: stablehlo.custom_call @xla_color_next_input_smem(%{{.*}}) {api_version = 2 : i32, backend_config = "", mhlo.frontend_attributes = {xla_coloring_hint = "true"}} : (tensor<8x128xf32>) -> tensor<8x128xf32>
// CHECK-NOT: xla_tpu_ctl.
func.func @color_all_sites_and_spaces(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
  %0 = xla_tpu_ctl.color %x <memory_space = hbm, site = producer> : tensor<8x128xf32>
  %1 = xla_tpu_ctl.color %0 <memory_space = hbm, site = consumer> : tensor<8x128xf32>
  %2 = xla_tpu_ctl.color %1 <memory_space = vmem, site = producer> : tensor<8x128xf32>
  %3 = xla_tpu_ctl.color %2 <memory_space = vmem, site = consumer> : tensor<8x128xf32>
  %4 = xla_tpu_ctl.color %3 <memory_space = smem, site = producer> : tensor<8x128xf32>
  %5 = xla_tpu_ctl.color %4 <memory_space = smem, site = consumer> : tensor<8x128xf32>
  return %5 : tensor<8x128xf32>
}

// -----

// CHECK-LABEL: func.func @layout_variants
// CHECK: stablehlo.custom_call @LayoutConstraint(%arg0) {backend_config = "", operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<16x128xbf16>) -> tensor<16x128xbf16>
// CHECK: stablehlo.custom_call @LayoutConstraint(%{{[0-9a-zA-Z_]+}}) {backend_config = "", operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>], result_tilings = {{\[\[}}dense<[8, 128]> : tensor<2xindex>, dense<[2, 1]> : tensor<2xindex>{{\]\]}}} : (tensor<16x128xbf16>) -> tensor<16x128xbf16>
// CHECK: stablehlo.custom_call @LayoutConstraint(%arg1) {backend_config = "", operand_layouts = [dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f32>) -> tensor<f32>
// CHECK-NOT: xla_tpu_ctl.
func.func @layout_variants(%x: tensor<16x128xbf16>, %s: tensor<f32>) -> (tensor<16x128xbf16>, tensor<f32>) {
  %untiled = xla_tpu_ctl.layout %x <layout = <minor_to_major = [0, 1]>> : tensor<16x128xbf16>
  %tiled = xla_tpu_ctl.layout %untiled
      <layout = <minor_to_major = [1, 0], tiles = [array<i64: 8, 128>, array<i64: 2, 1>]>>
      : tensor<16x128xbf16>
  %scalar = xla_tpu_ctl.layout %s <layout = <minor_to_major = []>> : tensor<f32>
  return %tiled, %scalar : tensor<16x128xbf16>, tensor<f32>
}

// -----

// CHECK-LABEL: func.func @pipeline_static_1d_pipelined
// CHECK-DAG: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[W:.*]]:2 = stablehlo.while(%[[ITER:.*]] = %[[ZERO]], %[[ACC:.*]] = %arg1) : tensor<i32>, tensor<64x128xf32> attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_pipeline_loop_carried_dus = "true", xla_post_fusion_pipelined_loop = "true", xla_while_loop_async_immediate_revisiting = "false", xla_while_loop_async_pipelining_levels = "2"}}
// CHECK-NEXT: cond {
// CHECK-NEXT:   %[[LIM:.*]] = stablehlo.constant dense<4> : tensor<i32>
// CHECK-NEXT:   %[[CMP:.*]] = stablehlo.compare LT, %[[ITER]], %[[LIM]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
// CHECK-NEXT:   stablehlo.return %[[CMP]] : tensor<i1>
// CHECK-NEXT: } do {
// CHECK-NOT:    stablehlo.remainder
// CHECK-NOT:    stablehlo.divide
// CHECK:        %[[ROW:.*]] = stablehlo.multiply %[[ITER]], %{{.*}} : tensor<i32>
// CHECK:        %[[SL:.*]] = stablehlo.dynamic_slice %arg0, %[[ROW]], %{{[0-9a-zA-Z_]+}}, sizes = [16, 128] {mhlo.frontend_attributes = {xla_while_loop_async_immediate_revisiting = "false"}}
// CHECK:        %[[UPD:.*]] = stablehlo.dynamic_update_slice %[[ACC]], %[[SL]], %[[ROW]], %{{[0-9a-zA-Z_]+}} {mhlo.frontend_attributes = {xla_disjoint_read_write_regions = "true"}}
// CHECK:        stablehlo.return %{{.*}}, %[[UPD]] : tensor<i32>, tensor<64x128xf32>
// CHECK-NEXT: }
// CHECK: return %[[W]]#1 : tensor<64x128xf32>
// CHECK-NOT: xla_tpu_ctl.
func.func @pipeline_static_1d_pipelined(
    %src: tensor<64x128xf32>, %init: tensor<64x128xf32>) -> tensor<64x128xf32> {
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %out = xla_tpu_ctl.pipeline grid(%c4) inits(%init)
      <buffering_level = 2,
       immediate_revisiting = false,
       pipeline_loop_carried_dus = true,
       post_fusion_pipelined = true>
      : (tensor<i32>), (tensor<64x128xf32>) -> (tensor<64x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<64x128xf32>):
    %c16 = stablehlo.constant dense<16> : tensor<i32>
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %row = stablehlo.multiply %i, %c16 : tensor<i32>
    %t = xla_tpu_ctl.block_slice %src[%row, %c0] sizes = [16, 128] <revisits_tile = false>
        : (tensor<64x128xf32>, tensor<i32>, tensor<i32>) -> tensor<16x128xf32>
    %next = xla_tpu_ctl.block_update %acc, %t[%row, %c0]
        : (tensor<64x128xf32>, tensor<16x128xf32>, tensor<i32>, tensor<i32>) -> tensor<64x128xf32>
    xla_tpu_ctl.yield %next : tensor<64x128xf32>
  }
  return %out : tensor<64x128xf32>
}

// -----

// CHECK-LABEL: func.func @pipeline_static_2d_default_levels
// CHECK: stablehlo.while(%[[I:.*]] = %{{.*}}, %[[A:.*]] = %arg0) : tensor<i32>, tensor<i32> attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true"}}
// CHECK-NEXT: cond {
// CHECK-NEXT:   %[[LIM:.*]] = stablehlo.constant dense<8> : tensor<i32>
// CHECK-NEXT:   %[[CMP:.*]] = stablehlo.compare LT, %[[I]], %[[LIM]]
// CHECK-NEXT:   stablehlo.return %[[CMP]]
// CHECK-NEXT: } do {
// CHECK:        %[[C4_B:.*]] = stablehlo.constant dense<4> : tensor<i32>
// CHECK:        %[[J:.*]] = stablehlo.remainder %[[I]], %[[C4_B]] : tensor<i32>
// CHECK:        %[[R:.*]] = stablehlo.divide %[[I]], %[[C4_B]] : tensor<i32>
// CHECK:        stablehlo.add %[[R]], %[[J]] : tensor<i32>
// CHECK:      }
// CHECK-NOT: xla_while_loop_async_pipelining_levels
// CHECK-NOT: xla_tpu_ctl.
func.func @pipeline_static_2d_default_levels(%init: tensor<i32>) -> tensor<i32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %out = xla_tpu_ctl.pipeline grid(%c2, %c4) inits(%init)
      : (tensor<i32>, tensor<i32>), (tensor<i32>) -> (tensor<i32>) {
  ^bb0(%r: tensor<i32>, %j: tensor<i32>, %acc: tensor<i32>):
    %s = stablehlo.add %r, %j : tensor<i32>
    %n = stablehlo.add %acc, %s : tensor<i32>
    xla_tpu_ctl.yield %n : tensor<i32>
  }
  return %out : tensor<i32>
}

// -----

// CHECK-LABEL: func.func @pipeline_dynamic_2d_grid
// CHECK-DAG: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[TRIP:.*]] = stablehlo.multiply %arg0, %arg1 : tensor<i32>
// CHECK: %[[W:.*]]:3 = stablehlo.while(%[[I:.*]] = %[[ZERO]], %[[A:.*]] = %arg2, %[[N:.*]] = %[[TRIP]]) : tensor<i32>, tensor<i32>, tensor<i32> attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "2"}}
// CHECK-NEXT: cond {
// CHECK-NEXT:   %[[CMP:.*]] = stablehlo.compare LT, %[[I]], %[[N]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
// CHECK-NEXT:   stablehlo.return %[[CMP]] : tensor<i1>
// CHECK-NEXT: } do {
// CHECK-NEXT:   %[[J:.*]] = stablehlo.remainder %[[I]], %arg1 : tensor<i32>
// CHECK-NEXT:   %[[R:.*]] = stablehlo.divide %[[I]], %arg1 : tensor<i32>
// CHECK:        stablehlo.return %{{.*}}, %{{.*}}, %[[N]] : tensor<i32>, tensor<i32>, tensor<i32>
// CHECK-NEXT: }
// CHECK: return %[[W]]#1 : tensor<i32>
// CHECK-NOT: xla_tpu_ctl.
func.func @pipeline_dynamic_2d_grid(%m: tensor<i32>, %n: tensor<i32>, %init: tensor<i32>) -> tensor<i32> {
  %out = xla_tpu_ctl.pipeline grid(%m, %n) inits(%init) <buffering_level = 2>
      : (tensor<i32>, tensor<i32>), (tensor<i32>) -> (tensor<i32>) {
  ^bb0(%i: tensor<i32>, %j: tensor<i32>, %acc: tensor<i32>):
    %s = stablehlo.add %i, %j : tensor<i32>
    %next = stablehlo.add %acc, %s : tensor<i32>
    xla_tpu_ctl.yield %next : tensor<i32>
  }
  return %out : tensor<i32>
}

// -----

// CHECK-LABEL: func.func @pipeline_short_trip_demotion
// CHECK: stablehlo.while
// CHECK:   stablehlo.dynamic_slice %arg0, %{{.*}}, sizes = [16] : (tensor<48xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK:   stablehlo.dynamic_update_slice %{{.*}}, %{{.*}}, %{{.*}} {mhlo.frontend_attributes = {ColorInputToHBM = "false", xla_disjoint_read_write_regions = "true"}}
// CHECK-NOT: xla_disable_while_loop_copies
// CHECK-NOT: xla_while_loop_async_pipelining_levels
// CHECK-NOT: xla_tpu_ctl.
func.func @pipeline_short_trip_demotion(%src: tensor<48xf32>, %init: tensor<48xf32>) -> tensor<48xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %out = xla_tpu_ctl.pipeline grid(%c3) inits(%init) <buffering_level = 2>
      : (tensor<i32>), (tensor<48xf32>) -> (tensor<48xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<48xf32>):
    %c16 = stablehlo.constant dense<16> : tensor<i32>
    %off = stablehlo.multiply %i, %c16 : tensor<i32>
    %t = xla_tpu_ctl.block_slice %src[%off] sizes = [16]
        : (tensor<48xf32>, tensor<i32>) -> tensor<16xf32>
    %next = xla_tpu_ctl.block_update %acc, %t[%off]
        : (tensor<48xf32>, tensor<16xf32>, tensor<i32>) -> tensor<48xf32>
    xla_tpu_ctl.yield %next : tensor<48xf32>
  }
  return %out : tensor<48xf32>
}

// -----

// CHECK-LABEL: func.func @pipeline_async_off_and_level1_dus
// First loop: pipelined with async_pipeliner = false -> levels = "0", DUS omits ColorInputToHBM.
// CHECK: stablehlo.while{{.*}} attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "0"}}
// CHECK:   stablehlo.dynamic_update_slice {{.*}} : (tensor<32xf32>, tensor<16xf32>, tensor<i32>) -> tensor<32xf32>
// Second loop: pipelined with buffering_level = 1 -> levels = "1", DUS omits ColorInputToHBM.
// CHECK: stablehlo.while{{.*}} attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "1"}}
// CHECK:   stablehlo.dynamic_update_slice {{.*}} {mhlo.frontend_attributes = {xla_disjoint_read_write_regions = "true"}}
// Third loop: buffering_level = 1 with pipeline_loop_carried_dus = true and block_update -> omits levels for XLA default 2, DUS omits ColorInputToHBM.
// CHECK: stablehlo.while{{.*}} attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_pipeline_loop_carried_dus = "true"}}
// CHECK:   stablehlo.dynamic_update_slice {{.*}} {mhlo.frontend_attributes = {xla_disjoint_read_write_regions = "true"}}
// Fourth loop: buffering_level = 1 with post_fusion_pipelined = true and stablehlo.dynamic_update_slice -> omits levels for XLA default 2.
// CHECK: stablehlo.while{{.*}} attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_post_fusion_pipelined_loop = "true"}}
// CHECK:   stablehlo.dynamic_update_slice {{.*}} : (tensor<32xf32>, tensor<16xf32>, tensor<i32>) -> tensor<32xf32>
// Fifth loop: buffering_level = 1 with pipeline_loop_carried_dus = true and no DUS -> keeps levels = "1".
// CHECK: stablehlo.while{{.*}} attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_pipeline_loop_carried_dus = "true", xla_while_loop_async_pipelining_levels = "1"}}
// Sixth loop: explicitly unpipelined -> DUS gets ColorInputToHBM = "false".
// CHECK: stablehlo.while(%{{.*}} = %{{.*}}, %{{.*}} = %{{.*}}) : tensor<i32>, tensor<32xf32>{{$}}
// CHECK:   stablehlo.dynamic_update_slice {{.*}} {mhlo.frontend_attributes = {ColorInputToHBM = "false", xla_disjoint_read_write_regions = "true"}}
// Seventh loop: zero carry unpipelined.
// CHECK: stablehlo.while(%{{.*}} = %{{.*}}) : tensor<i32>
// CHECK-NEXT: cond {
// CHECK:   stablehlo.return %{{.*}} : tensor<i32>
// CHECK-NEXT: }
// CHECK-NOT: xla_disable_while_loop_copies
// CHECK-NOT: xla_tpu_ctl.
func.func @pipeline_async_off_and_level1_dus(%src: tensor<32xf32>, %init: tensor<32xf32>) -> tensor<32xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %a = xla_tpu_ctl.pipeline grid(%c2) inits(%init) <async_pipeliner = false>
      : (tensor<i32>), (tensor<32xf32>) -> (tensor<32xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<32xf32>):
    %t = xla_tpu_ctl.block_slice %src[%i] sizes = [16] : (tensor<32xf32>, tensor<i32>) -> tensor<16xf32>
    %u = xla_tpu_ctl.block_update %acc, %t[%i] <disjoint = false> : (tensor<32xf32>, tensor<16xf32>, tensor<i32>) -> tensor<32xf32>
    xla_tpu_ctl.yield %u : tensor<32xf32>
  }
  %b = xla_tpu_ctl.pipeline grid(%c2) inits(%a) <buffering_level = 1>
      : (tensor<i32>), (tensor<32xf32>) -> (tensor<32xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<32xf32>):
    %t = xla_tpu_ctl.block_slice %src[%i] sizes = [16] : (tensor<32xf32>, tensor<i32>) -> tensor<16xf32>
    %u = xla_tpu_ctl.block_update %acc, %t[%i] : (tensor<32xf32>, tensor<16xf32>, tensor<i32>) -> tensor<32xf32>
    xla_tpu_ctl.yield %u : tensor<32xf32>
  }
  %c = xla_tpu_ctl.pipeline grid(%c4) inits(%b) <buffering_level = 1, pipeline_loop_carried_dus = true>
      : (tensor<i32>), (tensor<32xf32>) -> (tensor<32xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<32xf32>):
    %t = xla_tpu_ctl.block_slice %src[%i] sizes = [16] : (tensor<32xf32>, tensor<i32>) -> tensor<16xf32>
    %u = xla_tpu_ctl.block_update %acc, %t[%i] : (tensor<32xf32>, tensor<16xf32>, tensor<i32>) -> tensor<32xf32>
    xla_tpu_ctl.yield %u : tensor<32xf32>
  }
  %d = xla_tpu_ctl.pipeline grid(%c4) inits(%c) <buffering_level = 1, post_fusion_pipelined = true>
      : (tensor<i32>), (tensor<32xf32>) -> (tensor<32xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<32xf32>):
    %t = stablehlo.dynamic_slice %src, %i, sizes = [16] : (tensor<32xf32>, tensor<i32>) -> tensor<16xf32>
    %u = stablehlo.dynamic_update_slice %acc, %t, %i : (tensor<32xf32>, tensor<16xf32>, tensor<i32>) -> tensor<32xf32>
    xla_tpu_ctl.yield %u : tensor<32xf32>
  }
  %e = xla_tpu_ctl.pipeline grid(%c2) inits(%d) <buffering_level = 1, pipeline_loop_carried_dus = true>
      : (tensor<i32>), (tensor<32xf32>) -> (tensor<32xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<32xf32>):
    %n = stablehlo.add %acc, %src : tensor<32xf32>
    xla_tpu_ctl.yield %n : tensor<32xf32>
  }
  %f = xla_tpu_ctl.pipeline grid(%c4) inits(%e) <pipelined = false>
      : (tensor<i32>), (tensor<32xf32>) -> (tensor<32xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<32xf32>):
    %t = xla_tpu_ctl.block_slice %src[%i] sizes = [16] : (tensor<32xf32>, tensor<i32>) -> tensor<16xf32>
    %u = xla_tpu_ctl.block_update %acc, %t[%i] : (tensor<32xf32>, tensor<16xf32>, tensor<i32>) -> tensor<32xf32>
    xla_tpu_ctl.yield %u : tensor<32xf32>
  }
  xla_tpu_ctl.pipeline grid(%c2) <pipelined = false> : (tensor<i32>) {
  ^bb0(%i: tensor<i32>):
    %y = stablehlo.add %src, %src : tensor<32xf32>
    xla_tpu_ctl.yield
  }
  return %f : tensor<32xf32>
}

// -----

// CHECK-LABEL: func.func @pipeline_nesting_depth_limits
// 2 level nesting: outer has nested loop (demoted), inner at depth 1 is pipelined.
// CHECK: stablehlo.while{{.*}} : tensor<i32>, tensor<i32>{{$}}
// CHECK-NEXT: cond {
// CHECK:   stablehlo.while{{.*}} : tensor<i32>, tensor<i32> attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "2"}}
// 2 level nesting with allow_nested = true: outer pipelines at level 1 and its block_update omits ColorInputToHBM.
// CHECK: stablehlo.while{{.*}} : tensor<i32>, tensor<32xf32> attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "1"}}
// CHECK-NEXT: cond {
// CHECK:   stablehlo.while{{.*}} : tensor<i32>, tensor<16xf32> attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "2"}}
// CHECK:   stablehlo.dynamic_update_slice {{.*}} {mhlo.frontend_attributes = {xla_disjoint_read_write_regions = "true"}}
// 3 level nesting: depth 0 and 1 have nested loops, depth 2 hits enclosing_pipeline_depth >= 2.
// CHECK: stablehlo.while{{.*}} : tensor<i32>, tensor<i32>{{$}}
// CHECK-NEXT: cond {
// CHECK:   stablehlo.while{{.*}} : tensor<i32>, tensor<i32>{{$}}
// CHECK-NEXT:   cond {
// CHECK:     stablehlo.while{{.*}} : tensor<i32>, tensor<i32>{{$}}
// CHECK-NEXT:     cond {
// CHECK-NOT: xla_disable_while_loop_copies
// CHECK-NOT: xla_tpu_ctl.
func.func @pipeline_nesting_depth_limits(%init: tensor<i32>, %buf: tensor<32xf32>) -> (tensor<i32>, tensor<32xf32>) {
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %two = xla_tpu_ctl.pipeline grid(%c4) inits(%init) <buffering_level = 2>
      : (tensor<i32>), (tensor<i32>) -> (tensor<i32>) {
  ^bb0(%i: tensor<i32>, %a: tensor<i32>):
    %in = xla_tpu_ctl.pipeline grid(%c4) inits(%a) <buffering_level = 2>
        : (tensor<i32>), (tensor<i32>) -> (tensor<i32>) {
    ^bb0(%j: tensor<i32>, %b: tensor<i32>):
      %n = stablehlo.add %b, %j : tensor<i32>
      xla_tpu_ctl.yield %n : tensor<i32>
    }
    xla_tpu_ctl.yield %in : tensor<i32>
  }
  %nested_allowed = xla_tpu_ctl.pipeline grid(%c4) inits(%buf) <buffering_level = 1, allow_nested = true>
      : (tensor<i32>), (tensor<32xf32>) -> (tensor<32xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<32xf32>):
    %tile = xla_tpu_ctl.block_slice %buf[%i] sizes = [16] : (tensor<32xf32>, tensor<i32>) -> tensor<16xf32>
    %in = xla_tpu_ctl.pipeline grid(%c4) inits(%tile) <buffering_level = 2>
        : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
    ^bb0(%j: tensor<i32>, %b: tensor<16xf32>):
      %n = stablehlo.add %b, %b : tensor<16xf32>
      xla_tpu_ctl.yield %n : tensor<16xf32>
    }
    %u = xla_tpu_ctl.block_update %acc, %in[%i] : (tensor<32xf32>, tensor<16xf32>, tensor<i32>) -> tensor<32xf32>
    xla_tpu_ctl.yield %u : tensor<32xf32>
  }
  %three = xla_tpu_ctl.pipeline grid(%c4) inits(%two) <buffering_level = 2>
      : (tensor<i32>), (tensor<i32>) -> (tensor<i32>) {
  ^bb0(%i: tensor<i32>, %a: tensor<i32>):
    %mid = xla_tpu_ctl.pipeline grid(%c4) inits(%a) <buffering_level = 2>
        : (tensor<i32>), (tensor<i32>) -> (tensor<i32>) {
    ^bb0(%j: tensor<i32>, %b: tensor<i32>):
      %leaf = xla_tpu_ctl.pipeline grid(%c4) inits(%b) <buffering_level = 2>
          : (tensor<i32>), (tensor<i32>) -> (tensor<i32>) {
      ^bb0(%k: tensor<i32>, %c: tensor<i32>):
        %n = stablehlo.add %c, %k : tensor<i32>
        xla_tpu_ctl.yield %n : tensor<i32>
      }
      xla_tpu_ctl.yield %leaf : tensor<i32>
    }
    xla_tpu_ctl.yield %mid : tensor<i32>
  }
  return %three, %nested_allowed : tensor<i32>, tensor<32xf32>
}

// -----

func.func private @external_helper(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  return %x : tensor<16x128xf32>
}

// CHECK-LABEL: func.func @fusion_basic_and_skips
// CHECK: %[[PRE:.*]] = stablehlo.custom_call @xla_color_prev_output_vmem(%arg0)
// CHECK: %[[INS:.*]] = stablehlo.custom_call @xla_color_next_input_smem(%arg1)
// CHECK: %[[R0:.*]] = call @xla_tpu_ctl_fusion_0(%[[PRE]], %[[INS]], %arg2, %arg3)
// CHECK-SAME: mhlo.frontend_attributes = {FUSE_LIMIT = "8", _xla_tpu_native_bf16 = "true", buffering_level = "3", integer = "4", scoped_vmem_limit_kib = "512"}
// CHECK-NOT: MUST_FUSE
// CHECK-NOT: MAXIMAL_FUSE
// CHECK: %[[R1:.*]] = call @xla_tpu_ctl_fusion_1(%[[R0]]) : (tensor<16x128xf32>) -> tensor<16x128xf32>
// CHECK-NOT: MUST_FUSE
// CHECK-NOT: MAXIMAL_FUSE
// CHECK: return %[[R1]]
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_0
// CHECK: stablehlo.constant dense<2.000000e+00> : tensor<16x128xf32>
// CHECK-NEXT: stablehlo.add %arg0, %arg1 {mhlo.frontend_attributes = {MUST_FUSE = "1"}}
// CHECK-NEXT: stablehlo.optimization_barrier %{{.*}} : tensor<16x128xf32>
// CHECK-NEXT: stablehlo.custom_call @xla_color_prev_output_vmem(%{{.*}}) {api_version = 2 : i32, backend_config = "", mhlo.frontend_attributes = {xla_coloring_hint = "true"}}
// CHECK-NEXT: stablehlo.custom_call @LayoutConstraint(%{{.*}}) {backend_config = "", operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]}
// CHECK-NEXT: stablehlo.custom_call @Sharding(%{{.*}}) : (tensor<16x128xf32>) -> tensor<16x128xf32>
// CHECK-NEXT: call @external_helper(%{{.*}}) : (tensor<16x128xf32>) -> tensor<16x128xf32>
// CHECK-NEXT: stablehlo.multiply %{{.*}}, %arg3 {mhlo.frontend_attributes = {MUST_FUSE = "1"}}
// CHECK-NEXT: return %{{.*}} : tensor<16x128xf32>
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_1
// CHECK-NEXT: stablehlo.negate %arg0 {mhlo.frontend_attributes = {MAXIMAL_FUSE = "2"}}
// CHECK-NEXT: return
// CHECK-NOT: xla_tpu_ctl.
func.func @fusion_basic_and_skips(
    %x: tensor<16x128xf32>,
    %y: tensor<16x128xf32>,
    %z: tensor<16x128xf32>,
    %cap: tensor<16x128xf32>) -> tensor<16x128xf32> {
  %x_vmem = xla_tpu_ctl.color %x <memory_space = vmem, site = producer> : tensor<16x128xf32>
  %r0 = xla_tpu_ctl.fusion(%x_vmem, %y, %z)
      <scoped_vmem_limit_kib = 512,
       buffering_level = 3,
       fuse_limit = 8,
       integer = 4,
       native_bf16 = true,
       in_memory_spaces = [#xla_tpu_ctl.memory_space<vmem>, #xla_tpu_ctl.memory_space<smem>, unit]>
      : (tensor<16x128xf32>, tensor<16x128xf32>, tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>, %b: tensor<16x128xf32>, %c: tensor<16x128xf32>):
    %k = stablehlo.constant dense<2.0> : tensor<16x128xf32>
    %s = stablehlo.add %a, %b : tensor<16x128xf32>
    %bar = stablehlo.optimization_barrier %s : tensor<16x128xf32>
    %col = xla_tpu_ctl.color %bar <memory_space = vmem, site = producer> : tensor<16x128xf32>
    %lay = xla_tpu_ctl.layout %col <layout = <minor_to_major = [0, 1]>> : tensor<16x128xf32>
    %sh = stablehlo.custom_call @Sharding(%lay) : (tensor<16x128xf32>) -> tensor<16x128xf32>
    %ext = func.call @external_helper(%sh) : (tensor<16x128xf32>) -> tensor<16x128xf32>
    %m = stablehlo.multiply %ext, %cap : tensor<16x128xf32>
    xla_tpu_ctl.yield %m : tensor<16x128xf32>
  }
  %r1 = xla_tpu_ctl.fusion(%r0) <allow_split = true>
      : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>):
    %n = stablehlo.negate %a : tensor<16x128xf32>
    xla_tpu_ctl.yield %n : tensor<16x128xf32>
  }
  return %r1 : tensor<16x128xf32>
}

// -----

// CHECK-LABEL: func.func @nested_fusions_and_explicit_groups
// Existing numeric group "10" pushes auto assigned IDs to start at 11.
// Case 1: outer MAXIMAL_FUSE(11), inner MUST_FUSE(12) -> MUST_FUSE wins inside inner.
// Case 2: outer MUST_FUSE(10), inner MAXIMAL_FUSE -> outer MUST_FUSE(10) wins inside inner.
// Case 3: outer MAXIMAL_FUSE(13), inner MAXIMAL_FUSE -> outer MAXIMAL_FUSE(13) wins.
// Case 4: outer MUST_FUSE(14), inner MUST_FUSE -> outer MUST_FUSE(14) wins.
// CHECK: call @xla_tpu_ctl_fusion_0(%arg0) : (tensor<16xf32>) -> tensor<16xf32>
// CHECK: call @xla_tpu_ctl_fusion_2(%{{.*}}) : (tensor<16xf32>) -> tensor<16xf32>
// CHECK: call @xla_tpu_ctl_fusion_4(%{{.*}}) : (tensor<16xf32>) -> tensor<16xf32>
// CHECK: call @xla_tpu_ctl_fusion_6(%{{.*}}) : (tensor<16xf32>) -> tensor<16xf32>
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_0
// CHECK-NEXT: stablehlo.abs %arg0 {mhlo.frontend_attributes = {MAXIMAL_FUSE = "11"}}
// CHECK-NEXT: call @xla_tpu_ctl_fusion_1(%{{.*}}) : (tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT: return
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_1
// CHECK-NEXT: stablehlo.negate %arg0 {mhlo.frontend_attributes = {MUST_FUSE = "12"}}
// CHECK-NEXT: return
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_2
// CHECK-NEXT: stablehlo.abs %arg0 {mhlo.frontend_attributes = {MUST_FUSE = "10"}}
// CHECK-NEXT: call @xla_tpu_ctl_fusion_3(%{{.*}}) : (tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT: return
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_3
// CHECK-NEXT: stablehlo.exponential %arg0 {mhlo.frontend_attributes = {MUST_FUSE = "10"}}
// CHECK-NEXT: return
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_4
// CHECK-NEXT: stablehlo.abs %arg0 {mhlo.frontend_attributes = {MAXIMAL_FUSE = "13"}}
// CHECK-NEXT: call @xla_tpu_ctl_fusion_5(%{{.*}}) : (tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT: return
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_5
// CHECK-NEXT: stablehlo.cosine %arg0 {mhlo.frontend_attributes = {MAXIMAL_FUSE = "13"}}
// CHECK-NEXT: return
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_6
// CHECK-NEXT: stablehlo.abs %arg0 {mhlo.frontend_attributes = {MUST_FUSE = "14"}}
// CHECK-NEXT: call @xla_tpu_ctl_fusion_7(%{{.*}}) : (tensor<16xf32>) -> tensor<16xf32>
// CHECK-NEXT: return
//
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_7
// CHECK-NEXT: stablehlo.sine %arg0 {mhlo.frontend_attributes = {MUST_FUSE = "14"}}
// CHECK-NEXT: return
// CHECK-NOT: xla_tpu_ctl.
func.func @nested_fusions_and_explicit_groups(%x: tensor<16xf32>) -> tensor<16xf32> {
  %0 = xla_tpu_ctl.fusion(%x) <allow_split = true> : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    %t = stablehlo.abs %a : tensor<16xf32>
    %in = xla_tpu_ctl.fusion(%t) <allow_split = false> : (tensor<16xf32>) -> (tensor<16xf32>) {
    ^bb0(%b: tensor<16xf32>):
      %n = stablehlo.negate %b : tensor<16xf32>
      xla_tpu_ctl.yield %n : tensor<16xf32>
    }
    xla_tpu_ctl.yield %in : tensor<16xf32>
  }
  %1 = xla_tpu_ctl.fusion(%0) <allow_split = false, fusion_group = "10"> : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    %t = stablehlo.abs %a : tensor<16xf32>
    %in = xla_tpu_ctl.fusion(%t) <allow_split = true> : (tensor<16xf32>) -> (tensor<16xf32>) {
    ^bb0(%b: tensor<16xf32>):
      %e = stablehlo.exponential %b : tensor<16xf32>
      xla_tpu_ctl.yield %e : tensor<16xf32>
    }
    xla_tpu_ctl.yield %in : tensor<16xf32>
  }
  %2 = xla_tpu_ctl.fusion(%1) <allow_split = true> : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    %t = stablehlo.abs %a : tensor<16xf32>
    %in = xla_tpu_ctl.fusion(%t) <allow_split = true> : (tensor<16xf32>) -> (tensor<16xf32>) {
    ^bb0(%b: tensor<16xf32>):
      %c = stablehlo.cosine %b : tensor<16xf32>
      xla_tpu_ctl.yield %c : tensor<16xf32>
    }
    xla_tpu_ctl.yield %in : tensor<16xf32>
  }
  %3 = xla_tpu_ctl.fusion(%2) <allow_split = false> : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    %t = stablehlo.abs %a : tensor<16xf32>
    %in = xla_tpu_ctl.fusion(%t) <allow_split = false, fusion_group = "inner_ignored"> : (tensor<16xf32>) -> (tensor<16xf32>) {
    ^bb0(%b: tensor<16xf32>):
      %s = stablehlo.sine %b : tensor<16xf32>
      xla_tpu_ctl.yield %s : tensor<16xf32>
    }
    xla_tpu_ctl.yield %in : tensor<16xf32>
  }
  return %3 : tensor<16xf32>
}

// -----

// CHECK-LABEL: func.func @pipeline_scoped_vmem_inheritance
// CHECK: stablehlo.while
// CHECK-NEXT: cond {
// CHECK-NEXT:   stablehlo.constant dense<4> : tensor<i32>
// CHECK-NEXT:   stablehlo.compare LT, {{.*}} : (tensor<i32>, tensor<i32>) -> tensor<i1>
// CHECK-NEXT:   stablehlo.return
// CHECK-NEXT: } do {
// CHECK:        stablehlo.add %{{.*}}, %arg0 {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "1024"}}
// CHECK:        call @xla_tpu_ctl_fusion_0(%{{.*}}) {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "1024"}}
// CHECK:        call @xla_tpu_ctl_fusion_1(%{{.*}}) {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "256"}}
// CHECK:        stablehlo.while{{.*}} : tensor<i32>, tensor<16x128xf32> attributes {mhlo.frontend_attributes = {xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "2"}}
// CHECK-NEXT:   cond {
// CHECK-NEXT:     stablehlo.constant dense<4> : tensor<i32>
// CHECK-NEXT:     stablehlo.compare LT, {{.*}} : (tensor<i32>, tensor<i32>) -> tensor<i1>
// CHECK-NEXT:     stablehlo.return
// CHECK-NEXT:   } do {
// CHECK:          stablehlo.negate %{{.*}} {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "128"}}
// CHECK:          func.call @xla_tpu_ctl_fusion_2(%{{.*}}) {mhlo.frontend_attributes = {scoped_vmem_limit_kib = "128"}}
// CHECK:        }
// CHECK:        stablehlo.return
// CHECK-NEXT: }
// CHECK-NOT: xla_tpu_ctl.
func.func @pipeline_scoped_vmem_inheritance(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %out = xla_tpu_ctl.pipeline grid(%c4) inits(%x) <buffering_level = 2, scoped_vmem_limit_kib = 1024>
      : (tensor<i32>), (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16x128xf32>):
    %a = stablehlo.add %acc, %x : tensor<16x128xf32>
    %f0 = xla_tpu_ctl.fusion(%a) : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
    ^bb0(%u: tensor<16x128xf32>):
      %r = stablehlo.abs %u : tensor<16x128xf32>
      xla_tpu_ctl.yield %r : tensor<16x128xf32>
    }
    %f1 = xla_tpu_ctl.fusion(%f0) <scoped_vmem_limit_kib = 256> : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
    ^bb0(%u: tensor<16x128xf32>):
      %r = stablehlo.exponential %u : tensor<16x128xf32>
      xla_tpu_ctl.yield %r : tensor<16x128xf32>
    }
    %inner = xla_tpu_ctl.pipeline grid(%c4) inits(%f1) <buffering_level = 2, scoped_vmem_limit_kib = 128>
        : (tensor<i32>), (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
    ^bb0(%j: tensor<i32>, %b: tensor<16x128xf32>):
      %n = stablehlo.negate %b : tensor<16x128xf32>
      %f2 = xla_tpu_ctl.fusion(%n) : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
      ^bb0(%u: tensor<16x128xf32>):
        %r = stablehlo.cosine %u : tensor<16x128xf32>
        xla_tpu_ctl.yield %r : tensor<16x128xf32>
      }
      xla_tpu_ctl.yield %f2 : tensor<16x128xf32>
    }
    xla_tpu_ctl.yield %inner : tensor<16x128xf32>
  }
  return %out : tensor<16x128xf32>
}

// -----

// CHECK-LABEL: func.func @pipeline_disable_loop_instr_hoisting
// Pipelined loop gets both pipelining attrs and _xla_disable_loop_instr_hoisting.
// CHECK: stablehlo.while{{.*}} attributes {mhlo.frontend_attributes = {_xla_disable_loop_instr_hoisting = "true", xla_disable_while_loop_copies = "true", xla_while_loop_async_pipelining_levels = "2"}}
// Unpipelined loop still gets _xla_disable_loop_instr_hoisting.
// CHECK: stablehlo.while{{.*}} attributes {mhlo.frontend_attributes = {_xla_disable_loop_instr_hoisting = "true"}}
// Short trip demoted loop still gets _xla_disable_loop_instr_hoisting.
// CHECK: stablehlo.while{{.*}} attributes {mhlo.frontend_attributes = {_xla_disable_loop_instr_hoisting = "true"}}
// CHECK-NOT: xla_tpu_ctl.
func.func @pipeline_disable_loop_instr_hoisting(%init: tensor<16xf32>) -> tensor<16xf32> {
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %a = xla_tpu_ctl.pipeline grid(%c4) inits(%init)
      <buffering_level = 2, disable_loop_instr_hoisting = true>
      : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    %n = stablehlo.add %acc, %acc : tensor<16xf32>
    xla_tpu_ctl.yield %n : tensor<16xf32>
  }
  %b = xla_tpu_ctl.pipeline grid(%c4) inits(%a)
      <pipelined = false, disable_loop_instr_hoisting = true>
      : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    %n = stablehlo.add %acc, %acc : tensor<16xf32>
    xla_tpu_ctl.yield %n : tensor<16xf32>
  }
  %c = xla_tpu_ctl.pipeline grid(%c2) inits(%b)
      <buffering_level = 2, disable_loop_instr_hoisting = true>
      : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    %n = stablehlo.add %acc, %acc : tensor<16xf32>
    xla_tpu_ctl.yield %n : tensor<16xf32>
  }
  return %c : tensor<16xf32>
}

// -----

// CHECK-LABEL: func.func @window_config_export_inside_and_outside_fusion
// CHECK: %[[OUTER:.*]] = stablehlo.add %arg0, %arg0 {mhlo.frontend_attributes = {kernel_window_bounds = "1,2,4", output_window_bounds = "1,1,2"}} : tensor<8x128x256xbf16>
// CHECK: %[[CAP:.*]] = stablehlo.negate %arg1 {mhlo.frontend_attributes = {kernel_window_bounds = "1,4,2", output_window_bounds = "1,2,4"}} : tensor<8x256x128xbf16>
// CHECK: %[[R:.*]] = call @xla_tpu_ctl_fusion_0(%[[OUTER]], %[[CAP]]) {mhlo.frontend_attributes = {buffering_level = "3"}} : (tensor<8x128x256xbf16>, tensor<8x256x128xbf16>) -> tensor<8x128x128xf32>
// CHECK: return %[[R]]
// CHECK-LABEL: func.func private @xla_tpu_ctl_fusion_0
// CHECK: stablehlo.dot_general %arg0, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1] {mhlo.frontend_attributes = {MAXIMAL_FUSE = "sdpa_pv", kernel_window_bounds = "1,2,2", output_window_bounds = "1,2,1"}} : (tensor<8x128x256xbf16>, tensor<8x256x128xbf16>) -> tensor<8x128x128xf32>
// CHECK: return
// CHECK-NOT: xla_tpu_ctl.
func.func @window_config_export_inside_and_outside_fusion(
    %p: tensor<8x128x256xbf16>,
    %v: tensor<8x256x128xbf16>) -> tensor<8x128x128xf32> {
  %p2 = stablehlo.add %p, %p : tensor<8x128x256xbf16>
  %p2_w = xla_tpu_ctl.window_config %p2
      <output_window_bounds = [1, 1, 2],
       kernel_window_bounds = [1, 2, 4]>
      : tensor<8x128x256xbf16>
  %v_outer = stablehlo.negate %v : tensor<8x256x128xbf16>
  %res = xla_tpu_ctl.fusion(%p2_w)
      <allow_split = true, fusion_group = "sdpa_pv", buffering_level = 3>
      : (tensor<8x128x256xbf16>) -> (tensor<8x128x128xf32>) {
  ^bb0(%pa: tensor<8x128x256xbf16>):
    %va_w = xla_tpu_ctl.window_config %v_outer
        <output_window_bounds = [1, 2, 4],
         kernel_window_bounds = [1, 4, 2]>
        : tensor<8x256x128xbf16>
    %pv = stablehlo.dot_general %pa, %va_w,
        batching_dims = [0] x [0], contracting_dims = [2] x [1]
        : (tensor<8x128x256xbf16>, tensor<8x256x128xbf16>) -> tensor<8x128x128xf32>
    %pv_w = xla_tpu_ctl.window_config %pv
        <output_window_bounds = [1, 2, 1],
         kernel_window_bounds = [1, 2, 2]>
        : tensor<8x128x128xf32>
    xla_tpu_ctl.yield %pv_w : tensor<8x128x128xf32>
  }
  return %res : tensor<8x128x128xf32>
}
