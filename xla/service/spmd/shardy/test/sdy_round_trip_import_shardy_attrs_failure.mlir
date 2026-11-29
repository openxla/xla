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
// RUN: sdy_opt %s -xla-sdy-round-trip-import-shardy-attrs -split-input-file -verify-diagnostics

module attributes {
  mhlo.frontend_attributes = {
    xla.sdy.meshes = "{mesh = #sdy.mesh<[\"a\"=2]>}"
  }
} {
  func.func @func_result_sharding_missing_attr(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    // expected-error @+1 {{'stablehlo.custom_call' op expected unary FuncResultSharding with a single sharding}}
    %0 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {
      mhlo.frontend_attributes = {other = "1"}
    } : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}

// -----

module attributes {
  mhlo.frontend_attributes = {
    xla.sdy.meshes = "{mesh = #sdy.mesh<[\"a\"=2]>}"
  }
} {
  func.func @func_result_sharding_empty(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    // expected-error @+1 {{'stablehlo.custom_call' op expected unary FuncResultSharding with a single sharding}}
    %0 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {
      mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[]>"}
    } : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}

// -----

module attributes {
  mhlo.frontend_attributes = {
    xla.sdy.meshes = "{mesh = #sdy.mesh<[\"a\"=2]>}"
  }
} {
  func.func @func_result_sharding_two_entries(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    // expected-error @+1 {{'stablehlo.custom_call' op expected unary FuncResultSharding with a single sharding}}
    %0 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {
      mhlo.frontend_attributes = {
        xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{\"a\"}]>, <@mesh, [{}]>]>"
      }
    } : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}

// -----

module attributes {
  mhlo.frontend_attributes = {
    xla.sdy.meshes = "{mesh = #sdy.mesh<[\"a\"=2]>}"
  }
} {
  func.func @func_result_sharding_zero_operands() -> tensor<8xf32> {
    // expected-error @+1 {{'stablehlo.custom_call' op expected unary FuncResultSharding with a single sharding}}
    %0 = stablehlo.custom_call @xla.sdy.FuncResultSharding() {
      mhlo.frontend_attributes = {
        xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{\"a\"}]>]>"
      }
    } : () -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}

// -----

module attributes {
  mhlo.frontend_attributes = {
    xla.sdy.meshes = "{mesh = #sdy.mesh<[\"a\"=2]>}"
  }
} {
  func.func @func_result_sharding_mismatched_type(%arg0: tensor<8xf32>) -> tensor<4x2xf32> {
    // expected-error @+1 {{'stablehlo.custom_call' op expected unary FuncResultSharding with a single sharding}}
    %0 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {
      mhlo.frontend_attributes = {
        xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{\"a\"}]>]>"
      }
    } : (tensor<8xf32>) -> tensor<4x2xf32>
    return %0 : tensor<4x2xf32>
  }
}

// -----

module attributes {
  mhlo.frontend_attributes = {
    xla.sdy.meshes = "{mesh = #sdy.mesh<[], device_ids=[0]>}"
  }
} {
  func.func @func_result_sharding_inlined_non_tensor(%arg0: !stablehlo.token) -> !stablehlo.token {
    // expected-error @+1 {{'stablehlo.custom_call' op expected ranked tensor operand}}
    %0 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {
      mhlo.frontend_attributes = {
        xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, []>]>"
      }
    } : (!stablehlo.token) -> !stablehlo.token
    %1 = stablehlo.after_all %0 : !stablehlo.token
    return %1 : !stablehlo.token
  }
}

// -----

// expected-error @+1 {{expected DictionaryAttr for xla.sdy.meshes}}
module attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = "42"}
} {}

// -----

// expected-error @+1 {{expected MeshAttr for mesh "mesh"}}
module attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = "{mesh = 42}"}
} {}

// -----

// expected-error @+1 {{expected TensorShardingPerValueAttr for xla.sdy.tuple_args_shardings}}
module attributes {
  mhlo.frontend_attributes = {xla.sdy.tuple_args_shardings = "42"}
} {
  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    return %arg0 : tensor<8xf32>
  }
}

// -----

// expected-error @+1 {{expected TensorShardingPerValueAttr for xla.sdy.tuple_results_shardings}}
module attributes {
  mhlo.frontend_attributes = {xla.sdy.tuple_results_shardings = "42"}
} {
  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    return %arg0 : tensor<8xf32>
  }
}

// -----

// expected-error @+1 {{Number of actual shardings (1) does not match number of expected shardings (2 for xla.sdy.tuple_args_shardings) for function.}}
module attributes {
  mhlo.frontend_attributes = {
    xla.sdy.meshes = "{mesh = #sdy.mesh<[\"a\"=2]>}",
    xla.sdy.tuple_args_shardings = "#sdy.sharding_per_value<[<@mesh, [{\"a\"}]>]>"
  }
} {
  func.func @main(%arg0: tensor<8xf32>, %arg1: tensor<8xf32>) -> tensor<8xf32> {
    return %arg0 : tensor<8xf32>
  }
}

// -----

module attributes {
  mhlo.frontend_attributes = {
    xla.sdy.meshes = "{mesh = #sdy.mesh<[\"a\"=2]>}"
  }
} {
  func.func private @sparse_callee_empty_sharding(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    // expected-error @+1 {{'stablehlo.custom_call' op result shardings don't match number of values: 0 shardings vs 1 values}}
    %0 = stablehlo.custom_call @Sharding(%arg0) {
      mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[]>"}
    } : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }

  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    %0 = call @sparse_callee_empty_sharding(%arg0) {
      mhlo.frontend_attributes = {_xla_compute_type = "sparseoffload"}
    } : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
