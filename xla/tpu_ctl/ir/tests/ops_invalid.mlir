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
// RUN: xla-tpu-ctl-opt %s --split-input-file -verify-diagnostics

// Rule 1: HBM color inside a fusion body is an error.
func.func @rule1_hbm_color_in_fusion(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  %0 = xla_tpu_ctl.fusion(%x) : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>):
    // expected-error@+1 {{HBM color constraint is forbidden inside an xla_tpu_ctl.fusion body}}
    %c = xla_tpu_ctl.color %a <memory_space = hbm, site = producer> : tensor<16x128xf32>
    xla_tpu_ctl.yield %c : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 2: in_memory_spaces length mismatch.
func.func @rule2_in_memory_spaces_length_mismatch(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  // expected-error@+1 {{in_memory_spaces length (2) must match inputs count (1)}}
  %0 = xla_tpu_ctl.fusion(%x)
      <in_memory_spaces = [#xla_tpu_ctl.memory_space<vmem>, unit]>
      : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>):
    xla_tpu_ctl.yield %a : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 2: in_memory_spaces invalid entry type.
func.func @rule2_in_memory_spaces_invalid_entry(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  // expected-error@+1 {{in_memory_spaces entry #0 must be an #xla_tpu_ctl.memory_space attribute or unit}}
  %0 = xla_tpu_ctl.fusion(%x)
      <in_memory_spaces = ["vmem"]>
      : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>):
    xla_tpu_ctl.yield %a : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 2: fusion in_memory_spaces contradicts defining color (producer site).
func.func @rule2_in_memory_spaces_contradicts_producer(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  %h = xla_tpu_ctl.color %x <memory_space = hbm, site = producer> : tensor<16x128xf32>
  // expected-error@+1 {{operand #0 has in_memory_spaces constraint vmem, which contradicts defining xla_tpu_ctl.color memory space hbm}}
  %0 = xla_tpu_ctl.fusion(%h)
      <in_memory_spaces = [#xla_tpu_ctl.memory_space<vmem>]>
      : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>):
    xla_tpu_ctl.yield %a : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 2: fusion in_memory_spaces contradicts defining color (consumer site).
func.func @rule2_in_memory_spaces_contradicts_consumer(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  %s = xla_tpu_ctl.color %x <memory_space = smem, site = consumer> : tensor<16x128xf32>
  // expected-error@+1 {{operand #0 has in_memory_spaces constraint vmem, which contradicts defining xla_tpu_ctl.color memory space smem}}
  %0 = xla_tpu_ctl.fusion(%s)
      <in_memory_spaces = [#xla_tpu_ctl.memory_space<vmem>]>
      : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>):
    xla_tpu_ctl.yield %a : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 3: unknown property in prop-dict fails to parse.
func.func @rule3_unknown_property(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  // expected-error@+1 {{duplicate or unknown property in properties dictionary: vmem_kb}}
  %0 = xla_tpu_ctl.fusion(%x) <vmem_kb = 512> : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>):
    xla_tpu_ctl.yield %a : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 3: unknown unprefixed discardable attribute is rejected.
func.func @rule3_unknown_discardable_attr(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  // expected-error@+1 {{unexpected attribute 'vmem_kb'}}
  %0 = xla_tpu_ctl.fusion(%x) {vmem_kb = 512} : (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%a: tensor<16x128xf32>):
    xla_tpu_ctl.yield %a : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 3: invalid buffering_level on pipeline.
func.func @rule3_pipeline_buffering_level_zero(%n: tensor<i32>, %init: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{buffering_level must be >= 1, got 0}}
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) <buffering_level = 0>
      : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    xla_tpu_ctl.yield %acc : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 3: invalid scoped_vmem_limit_kib on pipeline.
func.func @rule3_pipeline_vmem_limit_nonpositive(%n: tensor<i32>, %init: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{scoped_vmem_limit_kib must be > 0, got 0}}
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) <scoped_vmem_limit_kib = 0>
      : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    xla_tpu_ctl.yield %acc : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 3: invalid fuse_limit on fusion.
func.func @rule3_fusion_fuse_limit_zero(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{fuse_limit must be >= 1, got 0}}
  %0 = xla_tpu_ctl.fusion(%x) <fuse_limit = 0> : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 3: empty fusion_group on fusion.
func.func @rule3_fusion_empty_group(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{fusion_group must not be empty}}
  %0 = xla_tpu_ctl.fusion(%x) <fusion_group = ""> : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 3: layout minor_to_major not a permutation.
func.func @rule3_layout_not_permutation(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  // expected-error@+1 {{minor_to_major must be a permutation of 0..rank-1}}
  %0 = xla_tpu_ctl.layout %x <layout = #xla_tpu_ctl.layout<minor_to_major = [0, 0]>> : tensor<16x128xf32>
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 3: layout minor_to_major length does not match rank.
func.func @rule3_layout_rank_mismatch(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  // expected-error@+1 {{layout minor_to_major length (3) must match input tensor rank (2)}}
  %0 = xla_tpu_ctl.layout %x <layout = #xla_tpu_ctl.layout<minor_to_major = [2, 1, 0]>> : tensor<16x128xf32>
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 3: layout non positive tile dimension.
func.func @rule3_layout_nonpositive_tile(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  // expected-error@+1 {{tile dimensions must be positive, got 0}}
  %0 = xla_tpu_ctl.layout %x <layout = #xla_tpu_ctl.layout<minor_to_major = [1, 0], tiles = [array<i64: 0, 128>]>> : tensor<16x128xf32>
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 3: layout empty tile dimension list.
func.func @rule3_layout_empty_tile(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  // expected-error@+1 {{tile dimensions must not be empty}}
  %0 = xla_tpu_ctl.layout %x <layout = #xla_tpu_ctl.layout<minor_to_major = [1, 0], tiles = [array<i64>]>> : tensor<16x128xf32>
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 4: HBM color inside a pipelined pipeline body is an error.
func.func @rule4_hbm_color_in_pipelined_body(%n: tensor<i32>, %x: tensor<16xf32>) -> tensor<16xf32> {
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%x) : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    %y = stablehlo.add %acc, %acc : tensor<16xf32>
    // expected-error@+1 {{HBM color constraint is forbidden inside a pipelined xla_tpu_ctl.pipeline body}}
    %c = xla_tpu_ctl.color %y <memory_space = hbm, site = producer> : tensor<16xf32>
    xla_tpu_ctl.yield %c : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 4: producer color directly on a pipeline carry block argument is an error.
func.func @rule4_producer_color_on_pipeline_carry(%n: tensor<i32>, %x: tensor<16xf32>) -> tensor<16xf32> {
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%x) : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    // expected-error@+1 {{producer color constraint cannot be applied directly to an xla_tpu_ctl.pipeline block argument}}
    %c = xla_tpu_ctl.color %acc <memory_space = vmem, site = producer> : tensor<16xf32>
    xla_tpu_ctl.yield %c : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 5: block_slice outside pipeline (top level) is an error.
func.func @rule5_block_slice_at_top_level(%src: tensor<64x128xf32>) -> tensor<16x128xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  // expected-error@+1 {{expects parent op 'xla_tpu_ctl.pipeline'}}
  %t = xla_tpu_ctl.block_slice %src[%c0, %c0] sizes = [16, 128]
      : (tensor<64x128xf32>, tensor<i32>, tensor<i32>) -> tensor<16x128xf32>
  return %t : tensor<16x128xf32>
}

// -----

// Rule 5: block_slice nested inside fusion inside pipeline is an error.
func.func @rule5_block_slice_in_fusion(%n: tensor<i32>, %src: tensor<64x128xf32>, %init: tensor<16x128xf32>) -> tensor<16x128xf32> {
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16x128xf32>):
    %f = xla_tpu_ctl.fusion(%src) : (tensor<64x128xf32>) -> (tensor<16x128xf32>) {
    ^bb0(%s: tensor<64x128xf32>):
      %c0 = stablehlo.constant dense<0> : tensor<i32>
      // expected-error@+1 {{expects parent op 'xla_tpu_ctl.pipeline'}}
      %t = xla_tpu_ctl.block_slice %s[%c0, %c0] sizes = [16, 128]
          : (tensor<64x128xf32>, tensor<i32>, tensor<i32>) -> tensor<16x128xf32>
      xla_tpu_ctl.yield %t : tensor<16x128xf32>
    }
    xla_tpu_ctl.yield %f : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 5: block_update nested inside stablehlo.if inside pipeline is an error.
func.func @rule5_block_update_in_stablehlo_if(
    %n: tensor<i32>, %pred: tensor<i1>,
    %init: tensor<64x128xf32>, %tile: tensor<16x128xf32>) -> tensor<64x128xf32> {
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<64x128xf32>) -> (tensor<64x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<64x128xf32>):
    %res = "stablehlo.if"(%pred) ({
      %c0 = stablehlo.constant dense<0> : tensor<i32>
      // expected-error@+1 {{expects parent op 'xla_tpu_ctl.pipeline'}}
      %u = xla_tpu_ctl.block_update %acc, %tile[%c0, %c0]
          : (tensor<64x128xf32>, tensor<16x128xf32>, tensor<i32>, tensor<i32>) -> tensor<64x128xf32>
      stablehlo.return %u : tensor<64x128xf32>
    }, {
      stablehlo.return %acc : tensor<64x128xf32>
    }) : (tensor<i1>) -> tensor<64x128xf32>
    xla_tpu_ctl.yield %res : tensor<64x128xf32>
  }
  return %0 : tensor<64x128xf32>
}

// -----

// Rule 5: block_slice start_indices must be 0D integer tensors.
func.func @rule5_block_slice_non_scalar_index(%n: tensor<i32>, %src: tensor<64x128xf32>, %idx: tensor<1xi32>) -> tensor<16x128xf32> {
  %init = stablehlo.constant dense<0.0> : tensor<16x128xf32>
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16x128xf32>):
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    // expected-error@+1 {{start_indices operand #0 must be a 0D integer tensor}}
    %t = xla_tpu_ctl.block_slice %src[%idx, %c0] sizes = [16, 128]
        : (tensor<64x128xf32>, tensor<1xi32>, tensor<i32>) -> tensor<16x128xf32>
    xla_tpu_ctl.yield %t : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 5: block_slice result shape mismatch with slice_sizes.
func.func @rule5_block_slice_shape_mismatch(%n: tensor<i32>, %src: tensor<64x128xf32>) -> tensor<32x128xf32> {
  %init = stablehlo.constant dense<0.0> : tensor<32x128xf32>
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<32x128xf32>) -> (tensor<32x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<32x128xf32>):
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    // expected-error@+1 {{result type 'tensor<32x128xf32>' must have static shape matching slice_sizes}}
    %t = xla_tpu_ctl.block_slice %src[%c0, %c0] sizes = [16, 128]
        : (tensor<64x128xf32>, tensor<i32>, tensor<i32>) -> tensor<32x128xf32>
    xla_tpu_ctl.yield %t : tensor<32x128xf32>
  }
  return %0 : tensor<32x128xf32>
}

// -----

// Rule 5: block_update exceeds dst dimension.
func.func @rule5_block_update_exceeds_dst(
    %n: tensor<i32>, %init: tensor<16x128xf32>, %tile: tensor<32x128xf32>) -> tensor<16x128xf32> {
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16x128xf32>):
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    // expected-error@+1 {{update dimension 0 (32) exceeds dst dimension (16)}}
    %u = xla_tpu_ctl.block_update %acc, %tile[%c0, %c0]
        : (tensor<16x128xf32>, tensor<32x128xf32>, tensor<i32>, tensor<i32>) -> tensor<16x128xf32>
    xla_tpu_ctl.yield %u : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 6: pipeline grid must be 0D tensor<i32>.
func.func @rule6_pipeline_non_0d_grid(%n: tensor<1xi32>, %init: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{grid operand #0 must be a 0D tensor<i32>}}
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<1xi32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    xla_tpu_ctl.yield %acc : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 6: pipeline empty grid is an error.
func.func @rule6_pipeline_empty_grid(%init: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{grid must have at least one dimension}}
  %0 = "xla_tpu_ctl.pipeline"(%init) <{operandSegmentSizes = array<i32: 0, 1>, pipelined = true, async_pipeliner = true, pipeline_loop_carried_dus = false, post_fusion_pipelined = false, disable_loop_instr_hoisting = false}> ({
  ^bb0(%acc: tensor<16xf32>):
    xla_tpu_ctl.yield %acc : tensor<16xf32>
  }) : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// Rule 6: pipeline block argument count mismatch.
func.func @rule6_pipeline_block_arg_mismatch(%n: tensor<i32>, %init: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{body block must have 2 arguments (1 grid coords + 1 carries), got 1}}
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%acc: tensor<16xf32>):
    xla_tpu_ctl.yield %acc : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 6: pipeline yield type mismatch.
func.func @rule6_pipeline_yield_type_mismatch(%n: tensor<i32>, %init: tensor<16xf32>, %other: tensor<8xf32>) -> tensor<16xf32> {
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    // expected-error@+1 {{operand #0 has type 'tensor<8xf32>', but parent 'xla_tpu_ctl.pipeline' expects 'tensor<16xf32>'}}
    xla_tpu_ctl.yield %other : tensor<8xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 6: pipeline result type mismatch with init type.
func.func @rule6_pipeline_init_result_mismatch(%n: tensor<i32>, %init: tensor<16xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{result #0 has type 'tensor<8xf32>', expected init type 'tensor<16xf32>'}}
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16xf32>) -> (tensor<8xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    xla_tpu_ctl.yield %acc : tensor<16xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

// Rule 3: invalid buffering_level and scoped_vmem_limit_kib on fusion.
func.func @rule3_fusion_buffering_level_zero(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{buffering_level must be >= 1, got 0}}
  %0 = xla_tpu_ctl.fusion(%x) <buffering_level = 0> : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 3: invalid scoped_vmem_limit_kib on fusion.
func.func @rule3_fusion_vmem_limit_negative(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{scoped_vmem_limit_kib must be > 0, got -64}}
  %0 = xla_tpu_ctl.fusion(%x) <scoped_vmem_limit_kib = -64> : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 3: layout tiles entry is not a DenseI64ArrayAttr.
func.func @rule3_layout_bad_tile_entry(%x: tensor<16x128xf32>) -> tensor<16x128xf32> {
  // expected-error@+1 {{each entry in tiles must be a DenseI64ArrayAttr}}
  %0 = xla_tpu_ctl.layout %x <layout = <minor_to_major = [1, 0], tiles = [8 : i64]>> : tensor<16x128xf32>
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 4: HBM color inside nested unpipelined pipeline within an outer pipelined pipeline.
func.func @rule4_hbm_color_in_nested_pipelined_body(%n: tensor<i32>, %x: tensor<16xf32>) -> tensor<16xf32> {
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%x) : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    %inner = xla_tpu_ctl.pipeline grid(%n) inits(%acc) <pipelined = false>
        : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
    ^bb0(%j: tensor<i32>, %inner_acc: tensor<16xf32>):
      %y = stablehlo.add %inner_acc, %inner_acc : tensor<16xf32>
      // expected-error@+1 {{HBM color constraint is forbidden inside a pipelined xla_tpu_ctl.pipeline body}}
      %c = xla_tpu_ctl.color %y <memory_space = hbm, site = producer> : tensor<16xf32>
      xla_tpu_ctl.yield %c : tensor<16xf32>
    }
    xla_tpu_ctl.yield %inner : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 5: block_slice boolean index is rejected.
func.func @rule5_block_slice_bool_index(%n: tensor<i32>, %src: tensor<64x128xf32>, %pred: tensor<i1>) -> tensor<16x128xf32> {
  %init = stablehlo.constant dense<0.0> : tensor<16x128xf32>
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16x128xf32>):
    // expected-error@+1 {{start_indices operand #0 must have a non boolean integer element type}}
    %t = xla_tpu_ctl.block_slice %src[%pred, %pred] sizes = [16, 128]
        : (tensor<64x128xf32>, tensor<i1>, tensor<i1>) -> tensor<16x128xf32>
    xla_tpu_ctl.yield %t : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 5: block_slice mixed start_indices element types are rejected.
func.func @rule5_block_slice_mixed_index_types(%n: tensor<i32>, %src: tensor<64x128xf32>) -> tensor<16x128xf32> {
  %init = stablehlo.constant dense<0.0> : tensor<16x128xf32>
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16x128xf32>) -> (tensor<16x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16x128xf32>):
    %c0_i32 = stablehlo.constant dense<0> : tensor<i32>
    %c0_i64 = stablehlo.constant dense<0> : tensor<i64>
    // expected-error@+1 {{start_indices operand #1 has element type 'i64', expected 'i32' to match start_indices operand #0}}
    %t = xla_tpu_ctl.block_slice %src[%c0_i32, %c0_i64] sizes = [16, 128]
        : (tensor<64x128xf32>, tensor<i32>, tensor<i64>) -> tensor<16x128xf32>
    xla_tpu_ctl.yield %t : tensor<16x128xf32>
  }
  return %0 : tensor<16x128xf32>
}

// -----

// Rule 5: block_slice slice_sizes exceeds src dimension.
func.func @rule5_block_slice_exceeds_src(%n: tensor<i32>, %src: tensor<16x128xf32>) -> tensor<32x128xf32> {
  %init = stablehlo.constant dense<0.0> : tensor<32x128xf32>
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<32x128xf32>) -> (tensor<32x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<32x128xf32>):
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    // expected-error@+1 {{slice_sizes[0] (32) exceeds src dimension size (16)}}
    %t = xla_tpu_ctl.block_slice %src[%c0, %c0] sizes = [32, 128]
        : (tensor<16x128xf32>, tensor<i32>, tensor<i32>) -> tensor<32x128xf32>
    xla_tpu_ctl.yield %t : tensor<32x128xf32>
  }
  return %0 : tensor<32x128xf32>
}

// -----

// Rule 5: block_update nested inside stablehlo.while inside pipeline is rejected.
func.func @rule5_block_update_in_stablehlo_while(
    %n: tensor<i32>, %init: tensor<64x128xf32>, %tile: tensor<16x128xf32>) -> tensor<64x128xf32> {
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<64x128xf32>) -> (tensor<64x128xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<64x128xf32>):
    %res = stablehlo.while(%iterArg = %acc) : tensor<64x128xf32>
    cond {
      %cond = stablehlo.constant dense<false> : tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %c0 = stablehlo.constant dense<0> : tensor<i32>
      // expected-error@+1 {{expects parent op 'xla_tpu_ctl.pipeline'}}
      %u = xla_tpu_ctl.block_update %iterArg, %tile[%c0, %c0]
          : (tensor<64x128xf32>, tensor<16x128xf32>, tensor<i32>, tensor<i32>) -> tensor<64x128xf32>
      stablehlo.return %u : tensor<64x128xf32>
    }
    xla_tpu_ctl.yield %res : tensor<64x128xf32>
  }
  return %0 : tensor<64x128xf32>
}

// -----

// Rule 6: pipeline body grid coordinate argument must be 0D tensor<i32>.
func.func @rule6_pipeline_coord_arg_type_mismatch(%n: tensor<i32>, %init: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{body grid coordinate argument #0 must be a 0D tensor<i32>, got 'tensor<i64>'}}
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i64>, %acc: tensor<16xf32>):
    xla_tpu_ctl.yield %acc : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 6: pipeline body carry argument type mismatch.
func.func @rule6_pipeline_carry_arg_type_mismatch(%n: tensor<i32>, %init: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error@+1 {{body carry argument #0 has type 'tensor<8xf32>', expected 'tensor<16xf32>'}}
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%init) : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<8xf32>):
    xla_tpu_ctl.yield %init : tensor<16xf32>
  }
  return %0 : tensor<16xf32>
}

// -----

// Rule 7: window_config input must be defined by an op, not a block argument.
func.func @rule7_window_config_block_arg(%x: tensor<8x128x128xf32>) -> tensor<8x128x128xf32> {
  // expected-error@+1 {{input must be defined by an operation, not a block argument}}
  %0 = xla_tpu_ctl.window_config %x
      <output_window_bounds = [1, 2, 1],
       kernel_window_bounds = [1, 2, 2]>
      : tensor<8x128x128xf32>
  return %0 : tensor<8x128x128xf32>
}

// -----

// Rule 7: window_config output_window_bounds must not be empty.
func.func @rule7_window_config_empty_output_bounds(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
  %y = stablehlo.add %x, %x : tensor<8x128xf32>
  // expected-error@+1 {{output_window_bounds must not be empty}}
  %0 = xla_tpu_ctl.window_config %y
      <output_window_bounds = [],
       kernel_window_bounds = [1, 2]>
      : tensor<8x128xf32>
  return %0 : tensor<8x128xf32>
}

// -----

// Rule 7: window_config kernel_window_bounds must not be empty.
func.func @rule7_window_config_empty_kernel_bounds(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
  %y = stablehlo.add %x, %x : tensor<8x128xf32>
  // expected-error@+1 {{kernel_window_bounds must not be empty}}
  %0 = xla_tpu_ctl.window_config %y
      <output_window_bounds = [1, 2],
       kernel_window_bounds = []>
      : tensor<8x128xf32>
  return %0 : tensor<8x128xf32>
}

// -----

// Rule 7: window_config output_window_bounds must be strictly positive.
func.func @rule7_window_config_nonpositive_output_bound(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
  %y = stablehlo.add %x, %x : tensor<8x128xf32>
  // expected-error@+1 {{output_window_bounds[1] must be > 0, got 0}}
  %0 = xla_tpu_ctl.window_config %y
      <output_window_bounds = [1, 0],
       kernel_window_bounds = [1, 2]>
      : tensor<8x128xf32>
  return %0 : tensor<8x128xf32>
}

// -----

// Rule 7: window_config kernel_window_bounds must be strictly positive.
func.func @rule7_window_config_nonpositive_kernel_bound(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
  %y = stablehlo.add %x, %x : tensor<8x128xf32>
  // expected-error@+1 {{kernel_window_bounds[0] must be > 0, got -1}}
  %0 = xla_tpu_ctl.window_config %y
      <output_window_bounds = [1, 2],
       kernel_window_bounds = [-1, 2]>
      : tensor<8x128xf32>
  return %0 : tensor<8x128xf32>
}

// -----

// Rule 7: window_config output_window_bounds length must match input rank.
func.func @rule7_window_config_rank_mismatch(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
  %y = stablehlo.add %x, %x : tensor<8x128xf32>
  // expected-error@+1 {{output_window_bounds length (3) must match input tensor rank (2)}}
  %0 = xla_tpu_ctl.window_config %y
      <output_window_bounds = [1, 2, 1],
       kernel_window_bounds = [1, 2, 2]>
      : tensor<8x128xf32>
  return %0 : tensor<8x128xf32>
}

// -----

// Rule 7: window_config rejects unknown unprefixed discardable attributes.
func.func @rule7_window_config_unknown_attr(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
  %y = stablehlo.add %x, %x : tensor<8x128xf32>
  // expected-error@+1 {{unexpected attribute 'extra'}}
  %0 = xla_tpu_ctl.window_config %y
      <output_window_bounds = [1, 2],
       kernel_window_bounds = [1, 2]>
      {extra = 1}
      : tensor<8x128xf32>
  return %0 : tensor<8x128xf32>
}

// -----

// Rule 7: window_config kernel_window_bounds length must match input rank.
func.func @rule7_window_config_kernel_rank_mismatch(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
  %y = stablehlo.add %x, %x : tensor<8x128xf32>
  // expected-error@+1 {{kernel_window_bounds length (3) must match input tensor rank (2)}}
  %0 = xla_tpu_ctl.window_config %y
      <output_window_bounds = [1, 2],
       kernel_window_bounds = [1, 2, 2]>
      : tensor<8x128xf32>
  return %0 : tensor<8x128xf32>
}

// -----

// Rule 3: duplicate explicit fusion_group on allow_split = false fusions.
func.func @rule3_fusion_duplicate_must_fuse_group(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-note@+1 {{previous fusion with the same fusion_group}}
  %0 = xla_tpu_ctl.fusion(%x) <allow_split = false, fusion_group = "dup">
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%a: tensor<16xf32>):
    xla_tpu_ctl.yield %a : tensor<16xf32>
  }
  // expected-error@+1 {{duplicate fusion_group 'dup' on non splittable (allow_split = false) fusion}}
  %1 = xla_tpu_ctl.fusion(%0) <fusion_group = "dup">
      : (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%b: tensor<16xf32>):
    xla_tpu_ctl.yield %b : tensor<16xf32>
  }
  return %1 : tensor<16xf32>
}

// -----

// Rule 3: duplicate MUST_FUSE fusion_group across sibling pipelines is rejected.
func.func @rule3_fusion_duplicate_must_fuse_group_across_pipelines(
    %n: tensor<i32>, %x: tensor<16xf32>) -> tensor<16xf32> {
  %0 = xla_tpu_ctl.pipeline grid(%n) inits(%x)
      : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%i: tensor<i32>, %acc: tensor<16xf32>):
    // expected-note@+1 {{previous fusion with the same fusion_group}}
    %f0 = xla_tpu_ctl.fusion(%acc) <allow_split = false, fusion_group = "qk">
        : (tensor<16xf32>) -> (tensor<16xf32>) {
    ^bb0(%a: tensor<16xf32>):
      xla_tpu_ctl.yield %a : tensor<16xf32>
    }
    xla_tpu_ctl.yield %f0 : tensor<16xf32>
  }
  %1 = xla_tpu_ctl.pipeline grid(%n) inits(%0)
      : (tensor<i32>), (tensor<16xf32>) -> (tensor<16xf32>) {
  ^bb0(%j: tensor<i32>, %acc2: tensor<16xf32>):
    // expected-error@+1 {{duplicate fusion_group 'qk' on non splittable (allow_split = false) fusion}}
    %f1 = xla_tpu_ctl.fusion(%acc2) <allow_split = false, fusion_group = "qk">
        : (tensor<16xf32>) -> (tensor<16xf32>) {
    ^bb0(%b: tensor<16xf32>):
      xla_tpu_ctl.yield %b : tensor<16xf32>
    }
    xla_tpu_ctl.yield %f1 : tensor<16xf32>
  }
  return %1 : tensor<16xf32>
}
