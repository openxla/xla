# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "td_library")
load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [":friends"],
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
    ],
)

td_library(
    name = "xla_tpu_ctl_td_files",
    srcs = glob(["*.td"]),
    compatible_with = get_compatible_with_portable(),
    includes = ["."],
    deps = [
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

gentbl_cc_library(
    name = "xla_tpu_ctl_dialect_inc_gen",
    compatible_with = get_compatible_with_portable(),
    strip_include_prefix = ".",
    tbl_outs = {
        "xla_tpu_ctl_dialect.h.inc": ["-gen-dialect-decls"],
        "xla_tpu_ctl_dialect.cc.inc": ["-gen-dialect-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "xla_tpu_ctl_dialect.td",
    deps = [":xla_tpu_ctl_td_files"],
)

gentbl_cc_library(
    name = "xla_tpu_ctl_attrs_inc_gen",
    compatible_with = get_compatible_with_portable(),
    strip_include_prefix = ".",
    tbl_outs = {
        "xla_tpu_ctl_enums.h.inc": ["-gen-enum-decls"],
        "xla_tpu_ctl_enums.cc.inc": ["-gen-enum-defs"],
        "xla_tpu_ctl_attrs.h.inc": ["-gen-attrdef-decls"],
        "xla_tpu_ctl_attrs.cc.inc": ["-gen-attrdef-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "xla_tpu_ctl_attrs.td",
    deps = [":xla_tpu_ctl_td_files"],
)

gentbl_cc_library(
    name = "xla_tpu_ctl_ops_inc_gen",
    compatible_with = get_compatible_with_portable(),
    strip_include_prefix = ".",
    tbl_outs = {
        "xla_tpu_ctl_ops.h.inc": ["-gen-op-decls"],
        "xla_tpu_ctl_ops.cc.inc": ["-gen-op-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "xla_tpu_ctl_ops.td",
    deps = [":xla_tpu_ctl_td_files"],
)

cc_library(
    name = "xla_tpu_ctl",
    srcs = [
        "xla_tpu_ctl_attrs.cc",
        "xla_tpu_ctl_dialect.cc",
        "xla_tpu_ctl_ops.cc",
    ],
    hdrs = [
        "xla_tpu_ctl_attrs.h",
        "xla_tpu_ctl_dialect.h",
        "xla_tpu_ctl_ops.h",
    ],
    deps = [
        ":xla_tpu_ctl_attrs_inc_gen",
        ":xla_tpu_ctl_dialect_inc_gen",
        ":xla_tpu_ctl_ops_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:DialectUtils",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
    ],
)

xla_cc_test(
    name = "xla_tpu_ctl_ops_test",
    srcs = ["xla_tpu_ctl_ops_test.cc"],
    deps = [
        ":xla_tpu_ctl",
        "//xla/service/llvm_ir:llvm_util",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
    ],
)
