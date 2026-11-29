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
// RUN: sdy_opt %s -xla-sdy-round-trip-import-pipeline='enable-hlo-sharding-v3=true' -split-input-file -verify-diagnostics

// expected-error @+1 {{failed to parse sharding 'bad'}}
func.func @invalid_arg_sharding(%arg0: tensor<8xf32> {mhlo.sharding = "bad"}) -> tensor<8xf32> {
  return %arg0 : tensor<8xf32>
}

// -----

// expected-error @+1 {{failed to parse sharding 'bad'}}
func.func @invalid_result_sharding(%arg0: tensor<8xf32>) -> (tensor<8xf32> {mhlo.sharding = "bad"}) {
  return %arg0 : tensor<8xf32>
}

// -----

func.func @invalid_op_sharding(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{failed to parse sharding 'bad'}}
  %0 = stablehlo.custom_call @Sharding(%arg0) {mhlo.sharding = "bad"} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

func.func @invalid_send_sharding(%arg0: tensor<8xf32>, %arg1: !stablehlo.token) -> !stablehlo.token {
  // expected-error @+1 {{failed to parse sharding 'bad'}}
  %0 = "stablehlo.send"(%arg0, %arg1) {
    channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>,
    is_host_transfer = true,
    mhlo.sharding = "bad"
  } : (tensor<8xf32>, !stablehlo.token) -> !stablehlo.token
  return %0 : !stablehlo.token
}

// -----

func.func @invalid_manual_call_sharding() -> tensor<8xf32> {
  // expected-error @+1 {{failed to parse sharding 'bad'}}
  %0 = call @xla.sdy.manual_computation_body() {mhlo.sharding = "bad"} : () -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

func.func private @xla.sdy.manual_computation_body() -> tensor<8xf32> {
  %0 = stablehlo.constant dense<0.0> : tensor<8xf32>
  return %0 : tensor<8xf32>
}
