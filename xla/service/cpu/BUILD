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

load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/tsl:tsl.bzl", "if_google", "internal_visibility")
load("//xla/tsl:tsl.default.bzl", "filegroup", "get_compatible_with_portable")
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")
load(":build_defs.bzl", "runtime_copts")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([":friends"]),
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
    ],
)

cc_library(
    name = "test_header_helper",
    testonly = True,
    hdrs = ["test_target_triple_helper.h"],
)

filegroup(
    name = "runtime_srcs",
    srcs = ["//xla/backends/cpu/runtime:runtime_srcs"],
    visibility = internal_visibility([":friends"]),
)

filegroup(
    name = "runtime_hdrs",
    srcs = ["//xla/backends/cpu/runtime:runtime_hdrs"],
    visibility = internal_visibility([":friends"]),
)

cc_library(
    name = "cpu_transfer_manager",
    hdrs = ["cpu_transfer_manager.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/cpu/runtime/transfer_manager:cpu_transfer_manager"],
)

cc_library(
    name = "cpu_compiler_pure",
    hdrs = ["cpu_compiler.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/cpu:cpu_compiler_pure"],
)

cc_library(
    name = "cpu_aot_compilation_result",
    srcs = ["cpu_aot_compilation_result.cc"],
    hdrs = ["cpu_aot_compilation_result.h"],
    deps = [
        ":cpu_executable",
        ":executable_proto_cc",
        "//xla:util",
        "//xla/backends/cpu:alias_info",
        "//xla/backends/cpu:buffer_allocation_info",
        "//xla/backends/cpu:buffer_allocation_info_util",
        "//xla/backends/cpu:constant_allocation",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_impl",
        "//xla/hlo/ir:hlo",
        "//xla/service:buffer_allocation",
        "//xla/service:buffer_assignment",
        "//xla/service:buffer_value",
        "//xla/service:compiler",
        "//xla/service:executable",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_profile_printer_data_cc",
        "//xla/service:hlo_proto_cc",
        "//xla/stream_executor:platform",
        "//xla/stream_executor/host:host_platform_id",
        "//xla/tsl/lib/strings:proto_serialization",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:config",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "cpu_compiler",
    hdrs = ["cpu_compiler.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/cpu:cpu_compiler"],
)

# Forwarding proto target kept temporarily for downstream consumers.
tf_proto_library(
    name = "executable_proto",
    srcs = ["executable.proto"],
    exports = ["//xla/backends/cpu/executable:executable_proto"],
    deps = ["//xla/backends/cpu/executable:executable_proto"],
)

cc_library(
    name = "cpu_executable",
    srcs = ["cpu_executable.cc"],
    hdrs = ["cpu_executable.h"],
    deps = [
        ":cpu_executable_run_options",
        ":executable_proto_cc",
        "//xla:executable_run_options",
        "//xla:shape_tree",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu:constant_allocation",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/runtime:buffer_allocations",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/backends/cpu/runtime:parallel_for_runner",
        "//xla/backends/cpu/runtime:thread_pool_task_runner",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_executor",
        "//xla/backends/cpu/runtime:xfeed_manager",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/ir:hlo_module_metadata",
        "//xla/service:buffer_assignment",
        "//xla/service:custom_call_status",
        "//xla/service:custom_call_status_internal",
        "//xla/service:executable",
        "//xla/service:hlo_module_executable",
        "//xla/service:hlo_profile_printer_data_cc",
        "//xla/service:hlo_proto_cc",
        "//xla/service:hlo_value",
        "//xla/service:maybe_owning_device_address",
        "//xla/service:shaped_buffer",
        "//xla/service:xla_debug_info_manager",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_address_allocator",
        "//xla/tsl/concurrency:async_value",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@eigen_archive//:eigen3",
        "@tsl//tsl/platform:denormal",
        "@tsl//tsl/platform:setround",
        "@tsl//tsl/profiler/lib:traceme",
    ],
)

xla_cc_test(
    name = "dot_op_emitter_test",
    srcs = ["dot_op_emitter_test.cc"],
    deps = [
        ":dot_op_emitter",
        ":target_machine_features_stub",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu:alignment",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service:hlo_module_config",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "target_machine_features_stub",
    testonly = 1,
    hdrs = ["target_machine_features_stub.h"],
    deps = [
        "//xla/backends/cpu/codegen:device_spec",
        "//xla/backends/cpu/codegen:target_machine_features",
        "@com_google_absl//absl/log",
    ],
)

cc_library(
    name = "dot_op_emitter",
    srcs = ["dot_op_emitter.cc"],
    hdrs = [
        "dot_op_emitter.h",
    ],
    deps = [
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/core:cpu_options",
        "//xla/hlo/ir:hlo",
        "//xla/service:hlo_module_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:check",
    ],
)

cc_library(
    name = "runtime_matmul",
)

cc_library(
    name = "runtime_single_threaded_conv2d",
)

cc_library(
    name = "runtime_single_threaded_matmul",
)

cc_library(
    name = "runtime_single_threaded_matmul_nomkl",
    compatible_with = get_compatible_with_portable(),
    copts = runtime_copts(),
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@eigen_archive//:eigen3",
    ],
)

cc_library(
    name = "ir_emission_utils",
    srcs = ["ir_emission_utils.cc"],
    hdrs = ["ir_emission_utils.h"],
    deps = [
        "//xla:shape_util",
        "//xla:util",
        "//xla:window_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu:alignment",
        "//xla/backends/cpu/codegen:device_spec",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/codegen:work_dimensions_util",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/transforms/expanders:scatter_utils",
        "//xla/hlo/utils:hlo_invariants",
        "@com_google_absl//absl/log:check",
    ],
)

xla_cc_test(
    name = "ir_emission_utils_test",
    srcs = ["ir_emission_utils_test.cc"],
    deps = [
        ":ir_emission_utils",
        ":target_machine_features_stub",
        "//xla/backends/cpu/codegen:device_spec",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:test",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "cpu_options",
    hdrs = ["cpu_options.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/cpu/core:cpu_options"],
)

xla_cc_test(
    name = "cpu_eigen_tensor_alignment_test",
    size = "small",
    srcs = ["cpu_eigen_tensor_alignment_test.cc"],
    deps = [
        ":ir_emission_utils",
        ":target_machine_features_stub",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:test",
        "//xla/tests:xla_internal_test_main",
    ],
)

xla_cc_test(
    name = "vectorized_reduce_with_no_vector_registers_test",
    size = "small",
    srcs = ["vectorized_reduce_with_no_vector_registers_test.cc"],
    tags = ["not_run:arm"],
    target_compatible_with = ["@platforms//cpu:x86_64"],
    deps = [
        ":cpu_compiler",
        ":test_header_helper",
        "//xla:util",
        "//xla/backends/cpu/runtime/transfer_manager:cpu_transfer_manager",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:test",
        "//xla/service:compiler",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
    ],
)

# Forwarding proto target kept temporarily for downstream consumers.
tf_proto_library(
    name = "backend_config_proto",
    srcs = ["backend_config.proto"],
    exports = ["//xla/backends/cpu/core:backend_config_proto"],
    deps = ["//xla/backends/cpu/core:backend_config_proto"],
)

cc_library(
    name = "cpu_symbol_repository",
    hdrs = ["cpu_symbol_repository.h"],
    deps = [
        "//xla:xla_proto_cc",
        "//xla/backends/cpu:target_machine_options",
        "//xla/service:symbol_repository",
    ],
)

cc_library(
    name = "cpu_executable_run_options",
    hdrs = ["cpu_executable_run_options.h"],
    deps = [
        "//xla/backends/cpu/collectives:cpu_collectives",
        "//xla/backends/cpu/runtime:parallel_for_runner",
    ],
)

cc_library(
    name = "function_library_loader",
    srcs = ["function_library_loader.cc"],
    hdrs = ["function_library_loader.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executable_proto_cc",
        "//xla:util",
        "//xla/backends/cpu/runtime:function_library",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:any_span",
    ],
)

cc_library(
    name = "cpu_aot_loader",
    srcs = ["cpu_aot_loader.cc"],
    hdrs = ["cpu_aot_loader.h"],
    deps = [
        ":cpu_aot_compilation_result",
        ":executable_proto_cc",
        ":function_library_loader",
        "//xla:util",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/service:compiled_module",
        "//xla/service:executable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
    ],
)

cc_library(
    name = "orc_function_library_loader",
    srcs = ["orc_function_library_loader.cc"],
    hdrs = ["orc_function_library_loader.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executable_proto_cc",
        ":function_library_loader",
        "//xla:util",
        "//xla/backends/cpu/codegen:builtin_definition_generator",
        "//xla/backends/cpu/codegen:execution_engine",
        "//xla/backends/cpu/codegen:object_loader",
        "//xla/backends/cpu/runtime:function_library",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:any_span",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:ir_headers",
    ],
)

cc_library(
    name = "shared_object_function_library_loader",
    hdrs = ["shared_object_function_library_loader.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executable_proto_cc",
        ":function_library_loader",
        "//xla:util",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/backends/cpu/runtime:shared_object_function_library",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_cc_test(
    name = "cpu_aot_loader_test",
    srcs = ["cpu_aot_loader_test.cc"],
    deps = [
        ":cpu_aot_compilation_result",
        ":cpu_aot_loader",
        ":executable_proto_cc",
        ":function_library_loader",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "cpu_aot_shared_object_loader_test",
    srcs = ["cpu_aot_shared_object_loader_test.cc"],
    data = [
        "//xla/backends/cpu/lite_aot/tests:add_so_aot",
        "//xla/backends/cpu/lite_aot/tests:dot_so_aot",
        "//xla/backends/cpu/lite_aot/tests:math_so_aot",
        "//xla/backends/cpu/lite_aot/tests:multiple_outputs_so_aot",
    ],
    tags = [
        "no_mac",
        "no_windows",
        "not_run:arm",
    ],
    target_compatible_with = select({
        "//xla/tsl:linux_aarch64": [],
        "//xla/tsl:linux_x86_64": [],
        "//conditions:default": ["@platforms//os:none"],
    }),
    deps = [
        ":executable_proto_cc",
        ":shared_object_function_library_loader",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:path",
    ],
)
