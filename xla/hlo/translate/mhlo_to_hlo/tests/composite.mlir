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
// RUN: xla-translate -split-input-file -verify-diagnostics -mlir-hlo-to-hlo-text %s | FileCheck %s

module @composite {
  // CHECK: HloModule composite, entry_computation_layout={()->f32[]}
  // CHECK: %[[ADD:add.[0-9]+]] ([[ARG0:Arg_0.[0-9]+]]: f32[]) -> f32[] {
  // CHECK:   %[[ARG0]] = f32[] parameter(0)
  // CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(2)
  // CHECK:   ROOT %add.{{[0-9]+}} = f32[] add(%[[ARG0]], %[[CONSTANT]])
  // CHECK: }
  // CHECK: ENTRY %main.{{[0-9]+}} () -> f32[] {
  // CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(42)
  // CHECK:   ROOT %call.{{[0-9]+}} = f32[] call(%[[CONSTANT]]), to_apply=%[[ADD]], is_composite=true, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.name="foo.bar",composite.version="1"}
  // CHECK: }
  func.func @main() -> tensor<f32> {
    %0 = mhlo.constant dense<4.200000e+01> : tensor<f32>
    %1 = mhlo.composite "foo.bar" %0 {
      composite_attributes = {
        n = 1 : i32,
        tensor = dense<1> : tensor<i32>
      },
      decomposition = @add,
      version = 1 : i32
    } : (tensor<f32>) -> tensor<f32>
    return %1 : tensor<f32>
  }
  func.func @add(%arg0: tensor<f32>) -> tensor<f32> {
    %0 = mhlo.constant dense<2.000000e+00> : tensor<f32>
    %1 = mhlo.add %arg0, %0 : tensor<f32>
    return %1 : tensor<f32>
  }
}

// -----

// zero-output composite
module @composite {
  //CHECK: HloModule composite, entry_computation_layout={()->()}
  //CHECK: %[[RETURN:return.[0-9]+]] ([[ARG:Arg_0.[0-9]+]]: f32[]) -> () {
  //CHECK:   %[[ARG]] = f32[] parameter(0)
  //CHECK:   ROOT %tuple.{{[0-9]+}} = () tuple()
  //CHECK: }
  //CHECK: ENTRY %main.{{[0-9]+}} () -> () {
  //CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(42)
  //CHECK:   %call.{{[0-9]+}} = () call(%[[CONSTANT]]), to_apply=%[[RETURN]], is_composite=true, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.name="foo.bar",composite.version="1"}
  //CHECK:   ROOT %tuple.{{[0-9]+}} = () tuple()
  //CHECK: }
  func.func @main() -> () {
    %0 = mhlo.constant dense<4.200000e+01> : tensor<f32>
    "mhlo.composite"(%0) {
      name = "foo.bar",
      composite_attributes = {
        n = 1 : i32,
        tensor = dense<1> : tensor<i32>
      },
      decomposition = @return,
      version = 1 : i32
    } : (tensor<f32>) -> ()
    return
  }
  func.func @return(%arg0: tensor<f32>) -> () {
    return
  }
}

// -----

// multi-output composite
module @composite {
  //CHECK: HloModule composite, entry_computation_layout={()->(f32[], f32[])}
  //CHECK: %[[ADD:add.[0-9]+]] ([[ARG:Arg_0.[0-9]+]]: f32[]) -> (f32[], f32[]) {
  //CHECK:   %[[ARG]] = f32[] parameter(0)
  //CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(2)
  //CHECK:   %[[ADDOP:add.[0-9]+]] = f32[] add(%[[ARG]], %[[CONSTANT]])
  //CHECK:   ROOT %tuple.{{[0-9]+}} = (f32[], f32[]) tuple(%[[ADDOP]], %[[ADDOP]])
  //CHECK: }
  //CHECK: ENTRY %main.{{[0-9]+}} () -> (f32[], f32[]) {
  //CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(42)
  //CHECK:   %[[CALL:call.[0-9]+]] = (f32[], f32[]) call(%[[CONSTANT]]), to_apply=%[[ADD]], is_composite=true, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.name="foo.bar",composite.version="1"}
  //CHECK:   %[[GTE0:get-tuple-element.[0-9]+]] = f32[] get-tuple-element(%[[CALL]]), index=0
  //CHECK:   %[[GTE1:get-tuple-element.[0-9]+]] = f32[] get-tuple-element(%[[CALL]]), index=1
  //CHECK:   ROOT %tuple.{{[0-9]+}} = (f32[], f32[]) tuple(%[[GTE0]], %[[GTE1]])
  //CHECK: }
  func.func @main() -> (tensor<f32>, tensor<f32>) {
    %0 = mhlo.constant dense<4.200000e+01> : tensor<f32>
    %result:2 = "mhlo.composite"(%0) {
      name = "foo.bar",
      composite_attributes = {
        n = 1 : i32,
        tensor = dense<1> : tensor<i32>
      },
      decomposition = @add,
      version = 1 : i32
    } : (tensor<f32>) -> (tensor<f32>, tensor<f32>)
    return %result#0, %result#1 : tensor<f32>, tensor<f32>
  }
  func.func @add(%arg0: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
    %0 = mhlo.constant dense<2.000000e+00> : tensor<f32>
    %1 = mhlo.add %arg0, %0 : tensor<f32>
    return %1, %1 : tensor<f32>, tensor<f32>
  }
}

// -----

// composite preserving frontend_attributes, sharding, and metadata
module @composite_attributes_sharding_and_metadata {
  // CHECK-LABEL: HloModule composite_attributes_sharding_and_metadata
  // CHECK: ENTRY %main.{{[0-9]+}} ([[ARG0:Arg_0.[0-9]+]]: bf16[8,128], [[ARG1:Arg_1.[0-9]+]]: bf16[8,128]) -> (bf16[8,128], bf16[8,128], bf16[8,128]) {
  // CHECK-DAG: %[[ARG0]] = bf16[8,128] parameter(0)
  // CHECK-DAG: %[[ARG1]] = bf16[8,128] parameter(1)
  // CHECK: %[[SINGLE:single_comp.[0-9]+]] = bf16[8,128] call(%[[ARG0]], %[[ARG1]]), to_apply=%single_add.{{[0-9]+}}, is_composite=true, sharding={devices=[2,1]<=[2]}, frontend_attributes={allow_excess_precision="false",composite.attributes={n = 1 : i32},composite.name="foo.single",composite.version="1"}, metadata={op_name="single_comp"}
  // CHECK: %[[MULTI:multi_comp.[0-9]+]] = (bf16[8,128], bf16[8,128]) call(%[[SINGLE]], %[[ARG1]]), to_apply=%multi_add.{{[0-9]+}}, is_composite=true, sharding={{[{][{]maximal device=0}, {replicated[}][}]}}, frontend_attributes={allow_excess_precision="false",composite.attributes={},composite.name="foo.multi",composite.version="0"}, metadata={op_name="multi_comp"}
  // CHECK-NEXT: %[[GTE0:multi_comp.[0-9]+]] = bf16[8,128] get-tuple-element(%[[MULTI]]), index=0, sharding={maximal device=0}, metadata={op_name="multi_comp"}
  // CHECK-NEXT: %[[GTE1:multi_comp.[0-9]+]] = bf16[8,128] get-tuple-element(%[[MULTI]]), index=1, sharding={replicated}, metadata={op_name="multi_comp"}
  // CHECK-NEXT: ROOT %tuple.{{[0-9]+}} = (bf16[8,128], bf16[8,128], bf16[8,128]) tuple(%[[SINGLE]], %[[GTE0]], %[[GTE1]])
  func.func @main(%arg0: tensor<8x128xbf16>, %arg1: tensor<8x128xbf16>) -> (tensor<8x128xbf16>, tensor<8x128xbf16>, tensor<8x128xbf16>) {
    %0 = stablehlo.composite "foo.single" %arg0, %arg1 {
      composite_attributes = {n = 1 : i32},
      decomposition = @single_add,
      mhlo.frontend_attributes = {allow_excess_precision = "false"},
      mhlo.sharding = "{devices=[2,1]<=[2]}",
      version = 1 : i32
    } : (tensor<8x128xbf16>, tensor<8x128xbf16>) -> tensor<8x128xbf16> loc("single_comp")
    %1:2 = "mhlo.composite"(%0, %arg1) {
      name = "foo.multi",
      decomposition = @multi_add,
      mhlo.frontend_attributes = {allow_excess_precision = "false"},
      mhlo.sharding = "{{maximal device=0}, {replicated}}"
    } : (tensor<8x128xbf16>, tensor<8x128xbf16>) -> (tensor<8x128xbf16>, tensor<8x128xbf16>) loc("multi_comp")
    return %0, %1#0, %1#1 : tensor<8x128xbf16>, tensor<8x128xbf16>, tensor<8x128xbf16>
  }
  func.func @single_add(%arg0: tensor<8x128xbf16>, %arg1: tensor<8x128xbf16>) -> tensor<8x128xbf16> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<8x128xbf16>
    return %0 : tensor<8x128xbf16>
  }
  func.func @multi_add(%arg0: tensor<8x128xbf16>, %arg1: tensor<8x128xbf16>) -> (tensor<8x128xbf16>, tensor<8x128xbf16>) {
    %0 = mhlo.add %arg0, %arg1 : tensor<8x128xbf16>
    %1 = mhlo.subtract %arg0, %arg1 : tensor<8x128xbf16>
    return %0, %1 : tensor<8x128xbf16>, tensor<8x128xbf16>
  }
}

// -----

// optional composite attributes
module @composite {
  // CHECK: HloModule composite, entry_computation_layout={()->f32[]}
  // CHECK: %[[ADD:add.[0-9]+]] ([[ARG:Arg_0.[0-9]+]]: f32[]) -> f32[] {
  // CHECK:   %[[ARG]] = f32[] parameter(0)
  // CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(2)
  // CHECK:   ROOT %add.{{[0-9]+}} = f32[] add(%[[ARG]], %[[CONSTANT]])
  // CHECK: }
  // CHECK: ENTRY %main.{{[0-9]+}} () -> f32[] {
  // CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(42)
  // CHECK:   ROOT %call.{{[0-9]+}} = f32[] call(%[[CONSTANT]]), to_apply=%[[ADD]], is_composite=true, frontend_attributes={composite.attributes={},composite.name="foo.bar",composite.version="1"}
  // CHECK: }
  func.func @main() -> tensor<f32> {
    %0 = mhlo.constant dense<4.200000e+01> : tensor<f32>
    %1 = mhlo.composite "foo.bar" %0 {
      decomposition = @add,
      version = 1 : i32
    } : (tensor<f32>) -> tensor<f32>
    return %1 : tensor<f32>
  }
  func.func @add(%arg0: tensor<f32>) -> tensor<f32> {
    %0 = mhlo.constant dense<2.000000e+00> : tensor<f32>
    %1 = mhlo.add %arg0, %0 : tensor<f32>
    return %1 : tensor<f32>
  }
}

// -----

// optional composite version
module @composite {
  // CHECK: HloModule composite, entry_computation_layout={()->f32[]}
  // CHECK: %[[ADD:add.[0-9]+]] ([[ARG:Arg_0.[0-9]+]]: f32[]) -> f32[] {
  // CHECK:   %[[ARG]] = f32[] parameter(0)
  // CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(2)
  // CHECK:   ROOT %add.{{[0-9]+}} = f32[] add(%[[ARG]], %[[CONSTANT]])
  // CHECK: }
  // CHECK: ENTRY %main.{{[0-9]+}} () -> f32[] {
  // CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(42)
  // CHECK:   ROOT %call.{{[0-9]+}} = f32[] call(%[[CONSTANT]]), to_apply=%[[ADD]], is_composite=true, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.name="foo.bar",composite.version="0"}
  // CHECK: }
  func.func @main() -> tensor<f32> {
    %0 = mhlo.constant dense<4.200000e+01> : tensor<f32>
    %1 = mhlo.composite "foo.bar" %0 {
      composite_attributes = {
        n = 1 : i32,
        tensor = dense<1> : tensor<i32>
      },
      decomposition = @add
    } : (tensor<f32>) -> tensor<f32>
    return %1 : tensor<f32>
  }
  func.func @add(%arg0: tensor<f32>) -> tensor<f32> {
    %0 = mhlo.constant dense<2.000000e+00> : tensor<f32>
    %1 = mhlo.add %arg0, %0 : tensor<f32>
    return %1 : tensor<f32>
  }
}

// -----

// optional composite attributes and version
module @composite {
  // CHECK: HloModule composite, entry_computation_layout={()->f32[]}
  // CHECK: %[[ADD:add.[0-9]+]] ([[ARG:Arg_0.[0-9]+]]: f32[]) -> f32[] {
  // CHECK:   %[[ARG]] = f32[] parameter(0)
  // CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(2)
  // CHECK:   ROOT %add.{{[0-9]+}} = f32[] add(%[[ARG]], %[[CONSTANT]])
  // CHECK: }
  // CHECK: ENTRY %main.{{[0-9]+}} () -> f32[] {
  // CHECK:   %[[CONSTANT:constant.[0-9]+]] = f32[] constant(42)
  // CHECK:   ROOT %call.{{[0-9]+}} = f32[] call(%[[CONSTANT]]), to_apply=%[[ADD]], is_composite=true, frontend_attributes={composite.attributes={},composite.name="foo.bar",composite.version="0"}
  // CHECK: }
  func.func @main() -> tensor<f32> {
    %0 = mhlo.constant dense<4.200000e+01> : tensor<f32>
    %1 = mhlo.composite "foo.bar" %0 {
      decomposition = @add
    } : (tensor<f32>) -> tensor<f32>
    return %1 : tensor<f32>
  }
  func.func @add(%arg0: tensor<f32>) -> tensor<f32> {
    %0 = mhlo.constant dense<2.000000e+00> : tensor<f32>
    %1 = mhlo.add %arg0, %0 : tensor<f32>
    return %1 : tensor<f32>
  }
}

// -----

// expected-error@+1 {{tuple sharding size does not match result count}}
module @stablehlo_composite_mismatched_tuple_sharding {
  func.func @main(%arg0: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
    %0:2 = stablehlo.composite "foo.bad" %arg0 {
      decomposition = @dup,
      mhlo.sharding = "{{replicated}}"
    } : (tensor<f32>) -> (tensor<f32>, tensor<f32>)
    return %0#0, %0#1 : tensor<f32>, tensor<f32>
  }
  func.func @dup(%arg0: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
    return %arg0, %arg0 : tensor<f32>, tensor<f32>
  }
}

// -----

// expected-error@+1 {{tuple sharding size does not match result count}}
module @mhlo_composite_mismatched_tuple_sharding {
  func.func @main(%arg0: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
    %0:2 = "mhlo.composite"(%arg0) {
      name = "foo.bad",
      decomposition = @dup,
      mhlo.sharding = "{{replicated}, {replicated}, {replicated}}"
    } : (tensor<f32>) -> (tensor<f32>, tensor<f32>)
    return %0#0, %0#1 : tensor<f32>, tensor<f32>
  }
  func.func @dup(%arg0: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
    return %arg0, %arg0 : tensor<f32>, tensor<f32>
  }
}
