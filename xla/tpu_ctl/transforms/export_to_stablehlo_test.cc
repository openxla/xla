/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/tpu_ctl/transforms/export_to_stablehlo.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "stablehlo/api/PortableApi.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_verifier.h"
#include "xla/side_effect_util.h"
#include "xla/xla_data.pb.h"

namespace xla::tpu_ctl {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Optional;
using ::testing::StrEq;

constexpr absl::string_view kStaticSdpaMlir = R"mlir(
module @sdpa_static_module {
  func.func @main(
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
}
)mlir";

constexpr absl::string_view kConvergedSdpaMlir = R"mlir(
module @sdpa_converged_module {
  func.func @main(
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
}
)mlir";

absl::StatusOr<std::unique_ptr<HloModule>> ParseAndLowerToVerifiedHlo(
    absl::string_view mlir_text) {
  mlir::MLIRContext context;
  ABSL_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> module,
                        ParseMlirModuleString(mlir_text, context));
  XlaComputation computation;
  ABSL_RETURN_IF_ERROR(MlirToXlaComputation(
      *module, computation, /*use_tuple_args=*/false, /*return_tuple=*/false,
      /*exec_build_options=*/nullptr));
  bool has_tpu_ctl_op = false;
  module->walk([&](mlir::Operation* op) {
    if (mlir::Dialect* dialect = op->getDialect();
        dialect && dialect->getNamespace() == "xla_tpu_ctl") {
      has_tpu_ctl_op = true;
    }
  });
  if (has_tpu_ctl_op) {
    return absl::InternalError("Unexpected xla_tpu_ctl op after export.");
  }
  ABSL_ASSIGN_OR_RETURN(
      HloModuleConfig config,
      HloModule::CreateModuleConfigFromProto(computation.proto(), {}));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloModule> hlo_module,
      HloModule::CreateFromProto(computation.proto(), config));
  HloVerifier verifier(/*layout_sensitive=*/false,
                       /*allow_mixed_precision=*/true);
  ABSL_RETURN_IF_ERROR(verifier.Run(hlo_module.get()).status());
  return hlo_module;
}

TEST(ExportToStablehloTest, StaticSdpaLowersToValidHlo) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndLowerToVerifiedHlo(kStaticSdpaMlir));

  EXPECT_THAT(hlo_module->ToString(), Not(HasSubstr("xla_tpu_ctl.")));

  int pipelined_while_count = 0;
  int total_while_count = 0;
  int dynamic_slice_count = 0;
  int dynamic_update_slice_count = 0;
  int layout_constraint_count = 0;
  int color_prev_vmem_count = 0;
  int color_next_vmem_count = 0;
  int call_count = 0;
  bool saw_qk_call_attrs = false;
  bool saw_pv_call_attrs = false;
  absl::flat_hash_set<std::string> must_fuse_ids;

  for (const HloComputation* comp : hlo_module->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      switch (inst->opcode()) {
        case HloOpcode::kWhile: {
          ++total_while_count;
          if (inst->get_frontend_attribute("xla_disable_while_loop_copies") ==
              "true") {
            ++pipelined_while_count;
            EXPECT_THAT(inst->get_frontend_attribute(
                            "xla_while_loop_async_pipelining_levels"),
                        Optional(StrEq("2")));
            EXPECT_THAT(inst->get_frontend_attribute(
                            "xla_while_loop_async_immediate_revisiting"),
                        Optional(StrEq("false")));
          }
          EXPECT_EQ(inst->get_frontend_attribute(kScopedVmemLimitKibAttr),
                    std::nullopt);
          // Ensure while level attributes never leak into cond or body ops.
          for (const HloComputation* sub :
               {inst->while_condition(), inst->while_body()}) {
            for (const HloInstruction* sub_inst : sub->instructions()) {
              if (sub_inst->opcode() == HloOpcode::kWhile) {
                continue;
              }
              EXPECT_EQ(sub_inst->get_frontend_attribute(
                            "xla_disable_while_loop_copies"),
                        std::nullopt);
              EXPECT_EQ(sub_inst->get_frontend_attribute(
                            "xla_while_loop_async_pipelining_levels"),
                        std::nullopt);
            }
          }
          for (const HloInstruction* cond_inst :
               inst->while_condition()->instructions()) {
            EXPECT_EQ(
                cond_inst->get_frontend_attribute(kScopedVmemLimitKibAttr),
                std::nullopt);
          }
          break;
        }
        case HloOpcode::kDynamicSlice: {
          ++dynamic_slice_count;
          EXPECT_THAT(inst->get_frontend_attribute(
                          "xla_while_loop_async_immediate_revisiting"),
                      Optional(StrEq("false")));
          break;
        }
        case HloOpcode::kDynamicUpdateSlice: {
          ++dynamic_update_slice_count;
          EXPECT_THAT(
              inst->get_frontend_attribute("xla_disjoint_read_write_regions"),
              Optional(StrEq("true")));
          EXPECT_THAT(inst->get_frontend_attribute("ColorInputToHBM"),
                      Optional(StrEq("false")));
          break;
        }
        case HloOpcode::kCustomCall: {
          const auto* custom_call = Cast<HloCustomCallInstruction>(inst);
          if (custom_call->custom_call_target() == "LayoutConstraint") {
            ++layout_constraint_count;
            EXPECT_TRUE(custom_call->layout_constrained());
            EXPECT_THAT(custom_call->shape().layout().minor_to_major(),
                        ElementsAre(1, 0));
            ASSERT_EQ(custom_call->shape().layout().tiles().size(), 2);
            EXPECT_THAT(custom_call->shape().layout().tiles(0).dimensions(),
                        ElementsAre(8, 128));
            EXPECT_THAT(custom_call->shape().layout().tiles(1).dimensions(),
                        ElementsAre(2, 1));
            EXPECT_EQ(custom_call->get_frontend_attribute(kMustFuseAttr),
                      std::nullopt);
            EXPECT_EQ(custom_call->get_frontend_attribute(kMaximalFuseAttr),
                      std::nullopt);
          } else if (custom_call->custom_call_target() ==
                     "xla_color_prev_output_vmem") {
            ++color_prev_vmem_count;
            EXPECT_THAT(
                custom_call->get_frontend_attribute("xla_coloring_hint"),
                Optional(StrEq("true")));
            EXPECT_EQ(custom_call->api_version(),
                      CustomCallApiVersion::API_VERSION_STATUS_RETURNING);
          } else if (custom_call->custom_call_target() ==
                     "xla_color_next_input_vmem") {
            ++color_next_vmem_count;
            EXPECT_THAT(
                custom_call->get_frontend_attribute("xla_coloring_hint"),
                Optional(StrEq("true")));
            EXPECT_EQ(custom_call->api_version(),
                      CustomCallApiVersion::API_VERSION_STATUS_RETURNING);
          }
          break;
        }
        case HloOpcode::kCall: {
          ++call_count;
          EXPECT_EQ(inst->get_frontend_attribute(kMustFuseAttr), std::nullopt);
          EXPECT_EQ(inst->get_frontend_attribute(kMaximalFuseAttr),
                    std::nullopt);
          if (inst->get_frontend_attribute(kScopedVmemLimitKibAttr) == "512" &&
              inst->get_frontend_attribute(kXlaTpuNativeBf16Attr) == "true") {
            saw_qk_call_attrs = true;
          }
          if (inst->get_frontend_attribute(kScopedVmemLimitKibAttr) == "256" &&
              inst->get_frontend_attribute(kXlaTpuNativeBf16Attr) ==
                  std::nullopt) {
            saw_pv_call_attrs = true;
          }
          break;
        }
        case HloOpcode::kDot: {
          std::optional<std::string> group =
              inst->get_frontend_attribute(kMustFuseAttr);
          ASSERT_TRUE(group.has_value());
          must_fuse_ids.insert(*group);
          EXPECT_EQ(inst->get_frontend_attribute(kMaximalFuseAttr),
                    std::nullopt);
          break;
        }
        case HloOpcode::kConstant: {
          EXPECT_EQ(inst->get_frontend_attribute(kMustFuseAttr), std::nullopt);
          EXPECT_EQ(inst->get_frontend_attribute(kMaximalFuseAttr),
                    std::nullopt);
          break;
        }
        default:
          break;
      }
    }
  }

  EXPECT_EQ(total_while_count, 2);
  EXPECT_EQ(pipelined_while_count, 1);
  EXPECT_EQ(dynamic_slice_count, 3);
  EXPECT_EQ(dynamic_update_slice_count, 1);
  EXPECT_EQ(layout_constraint_count, 1);
  EXPECT_EQ(color_prev_vmem_count, 1);
  EXPECT_EQ(color_next_vmem_count, 1);
  EXPECT_EQ(call_count, 2);
  EXPECT_TRUE(saw_qk_call_attrs);
  EXPECT_TRUE(saw_pv_call_attrs);
  EXPECT_EQ(must_fuse_ids.size(), 2);
}

TEST(ExportToStablehloTest, ConvergedSdpaLowersToValidHlo) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndLowerToVerifiedHlo(kConvergedSdpaMlir));

  EXPECT_THAT(hlo_module->ToString(), Not(HasSubstr("xla_tpu_ctl.")));

  int total_while_count = 0;
  int level2_while_count = 0;
  int level1_while_count = 0;
  int unpipelined_while_count = 0;
  int cond_compares_two_gtes_count = 0;
  int outer_dynamic_slice_count = 0;
  int inner_dynamic_slice_count = 0;
  int dynamic_update_slice_count = 0;
  int layout_constraint_count = 0;
  int color_next_vmem_count = 0;
  int opt_barrier_count = 0;
  int call_count = 0;
  int qk_dot_count = 0;
  int pv_dot_with_window_config_count = 0;

  for (const HloComputation* comp : hlo_module->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      switch (inst->opcode()) {
        case HloOpcode::kWhile: {
          ++total_while_count;
          EXPECT_THAT(
              inst->get_frontend_attribute("_xla_disable_loop_instr_hoisting"),
              Optional(StrEq("true")));
          const HloInstruction* root =
              inst->while_condition()->root_instruction();
          if (root->opcode() == HloOpcode::kCompare &&
              root->operand(0)->opcode() == HloOpcode::kGetTupleElement &&
              root->operand(1)->opcode() == HloOpcode::kGetTupleElement) {
            ++cond_compares_two_gtes_count;
          }
          if (inst->get_frontend_attribute("xla_disable_while_loop_copies") ==
              "true") {
            std::optional<std::string> levels = inst->get_frontend_attribute(
                "xla_while_loop_async_pipelining_levels");
            if (levels == "2") {
              ++level2_while_count;
            } else if (levels == "1") {
              ++level1_while_count;
            }
          } else {
            ++unpipelined_while_count;
          }
          break;
        }
        case HloOpcode::kDynamicSlice: {
          EXPECT_THAT(inst->get_frontend_attribute(
                          "xla_while_loop_async_immediate_revisiting"),
                      Optional(StrEq("false")));
          if (inst->shape().dimensions(1) == 128) {
            ++outer_dynamic_slice_count;
            EXPECT_EQ(inst->get_frontend_attribute(kScopedVmemLimitKibAttr),
                      std::nullopt);
          } else {
            ++inner_dynamic_slice_count;
            EXPECT_THAT(inst->get_frontend_attribute(kScopedVmemLimitKibAttr),
                        Optional(StrEq("65536")));
          }
          break;
        }
        case HloOpcode::kDynamicUpdateSlice: {
          ++dynamic_update_slice_count;
          EXPECT_THAT(
              inst->get_frontend_attribute("xla_disjoint_read_write_regions"),
              Optional(StrEq("true")));
          EXPECT_EQ(inst->get_frontend_attribute("ColorInputToHBM"),
                    std::nullopt);
          EXPECT_EQ(inst->get_frontend_attribute(kScopedVmemLimitKibAttr),
                    std::nullopt);
          break;
        }
        case HloOpcode::kOptimizationBarrier: {
          ++opt_barrier_count;
          break;
        }
        case HloOpcode::kCustomCall: {
          const auto* custom_call = Cast<HloCustomCallInstruction>(inst);
          if (custom_call->custom_call_target() == "LayoutConstraint") {
            ++layout_constraint_count;
            EXPECT_TRUE(custom_call->layout_constrained());
            EXPECT_THAT(custom_call->shape().layout().minor_to_major(),
                        ElementsAre(1, 2, 0));
            ASSERT_EQ(custom_call->shape().layout().tiles().size(), 2);
            EXPECT_THAT(custom_call->shape().layout().tiles(0).dimensions(),
                        ElementsAre(8, 128));
            EXPECT_THAT(custom_call->shape().layout().tiles(1).dimensions(),
                        ElementsAre(2, 1));
            EXPECT_EQ(custom_call->get_frontend_attribute(kMustFuseAttr),
                      std::nullopt);
            EXPECT_EQ(custom_call->get_frontend_attribute(kMaximalFuseAttr),
                      std::nullopt);
          } else if (custom_call->custom_call_target() ==
                     "xla_color_next_input_vmem") {
            ++color_next_vmem_count;
            EXPECT_THAT(
                custom_call->get_frontend_attribute("xla_coloring_hint"),
                Optional(StrEq("true")));
            EXPECT_EQ(custom_call->api_version(),
                      CustomCallApiVersion::API_VERSION_STATUS_RETURNING);
          }
          break;
        }
        case HloOpcode::kCall: {
          ++call_count;
          EXPECT_EQ(inst->get_frontend_attribute(kMustFuseAttr), std::nullopt);
          EXPECT_EQ(inst->get_frontend_attribute(kMaximalFuseAttr),
                    std::nullopt);
          EXPECT_THAT(inst->get_frontend_attribute(kBufferingLevelAttr),
                      Optional(StrEq("3")));
          EXPECT_THAT(inst->get_frontend_attribute(kScopedVmemLimitKibAttr),
                      Optional(StrEq("65536")));
          break;
        }
        case HloOpcode::kDot: {
          EXPECT_EQ(inst->get_frontend_attribute(kMustFuseAttr), std::nullopt);
          std::optional<std::string> group =
              inst->get_frontend_attribute(kMaximalFuseAttr);
          ASSERT_TRUE(group.has_value());
          if (*group == "sdpa_qk") {
            ++qk_dot_count;
            EXPECT_EQ(inst->get_frontend_attribute(kOutputWindowBoundsAttr),
                      std::nullopt);
            EXPECT_EQ(inst->get_frontend_attribute(kKernelWindowBoundsAttr),
                      std::nullopt);
          } else if (*group == "sdpa_pv") {
            ++pv_dot_with_window_config_count;
            EXPECT_THAT(inst->shape().dimensions(), ElementsAre(8, 129, 128));
            EXPECT_THAT(inst->get_frontend_attribute(kOutputWindowBoundsAttr),
                        Optional(StrEq("1,17,1")));
            EXPECT_THAT(inst->get_frontend_attribute(kKernelWindowBoundsAttr),
                        Optional(StrEq("1,17,2")));
          }
          break;
        }
        default:
          break;
      }
    }
  }

  EXPECT_EQ(total_while_count, 3);
  EXPECT_EQ(level2_while_count, 1);
  EXPECT_EQ(level1_while_count, 2);
  EXPECT_EQ(unpipelined_while_count, 0);
  EXPECT_EQ(cond_compares_two_gtes_count, 3);
  EXPECT_EQ(outer_dynamic_slice_count, 1);
  EXPECT_EQ(inner_dynamic_slice_count, 4);
  EXPECT_EQ(dynamic_update_slice_count, 1);
  EXPECT_EQ(layout_constraint_count, 2);
  EXPECT_EQ(color_next_vmem_count, 1);
  EXPECT_EQ(opt_barrier_count, 2);
  EXPECT_EQ(call_count, 4);
  EXPECT_EQ(qk_dot_count, 2);
  EXPECT_EQ(pv_dot_with_window_config_count, 2);
}

TEST(ExportToStablehloTest, NoOpWhenModuleHasNoTpuCtlOps) {
  constexpr absl::string_view kPureStablehlo = R"mlir(
    func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
      %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
      return %0 : tensor<4xf32>
    }
  )mlir";
  mlir::MLIRContext context;
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModuleString(kPureStablehlo, context));
  mlir::Operation* add_op_before =
      &module->getBody()->front().getRegion(0).front().front();

  mlir::PassManager pm(&context);
  addXlaTpuCtlExportPipeline(pm);
  ASSERT_TRUE(mlir::succeeded(pm.run(*module)));

  mlir::Operation* add_op_after =
      &module->getBody()->front().getRegion(0).front().front();
  EXPECT_EQ(add_op_before, add_op_after);
}

TEST(ExportToStablehloTest, RejectsDuplicateMustFuseGroupAcrossFunctions) {
  constexpr absl::string_view kDuplicateAcrossFuncs = R"mlir(
    module {
      func.func @first(%x: tensor<16xf32>) -> tensor<16xf32> {
        %0 = xla_tpu_ctl.fusion(%x) <allow_split = false, fusion_group = "dup">
            : (tensor<16xf32>) -> (tensor<16xf32>) {
        ^bb0(%a: tensor<16xf32>):
          xla_tpu_ctl.yield %a : tensor<16xf32>
        }
        return %0 : tensor<16xf32>
      }
      func.func @second(%x: tensor<16xf32>) -> tensor<16xf32> {
        %0 = xla_tpu_ctl.fusion(%x) <allow_split = false, fusion_group = "dup">
            : (tensor<16xf32>) -> (tensor<16xf32>) {
        ^bb0(%a: tensor<16xf32>):
          xla_tpu_ctl.yield %a : tensor<16xf32>
        }
        return %0 : tensor<16xf32>
      }
    }
  )mlir";
  mlir::MLIRContext context;
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModuleString(kDuplicateAcrossFuncs, context));

  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic& diag) {
    diagnostic += diag.str();
    diagnostic += "\n";
    return mlir::success();
  });
  mlir::PassManager pm(&context);
  addXlaTpuCtlExportPipeline(pm);
  EXPECT_TRUE(mlir::failed(pm.run(*module)));
  EXPECT_THAT(diagnostic, HasSubstr("duplicate fusion_group 'dup'"));
}

TEST(ExportToStablehloTest, SerializeExportsTpuCtlOps) {
  std::string current_version = mlir::stablehlo::getCurrentVersion();
  for (absl::string_view mlir_text : {kStaticSdpaMlir, kConvergedSdpaMlir}) {
    mlir::MLIRContext context;
    ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                         ParseMlirModuleString(mlir_text, context));
    ASSERT_OK_AND_ASSIGN(std::string blob,
                         SerializeUsingVersionedStablehlo(
                             *module, current_version, GetDefaultSdyVersion(),
                             /*inplace=*/false,
                             /*allow_mixed_serialization=*/true));
    EXPECT_THAT(blob, HasSubstr("StableHLO_v"));
  }
}

}  // namespace
}  // namespace xla::tpu_ctl
