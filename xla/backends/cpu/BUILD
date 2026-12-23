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

load(
    "//xla:xla.default.bzl",
    "xla_cc_test",
    "xla_internal",
)
load("//xla/backends/cpu:package_groups.bzl", "xla_cpu_backend_access")
load("//xla/tests:build_defs.bzl", "xla_test")
load("//xla/tsl:tsl.bzl", "internal_visibility", "tsl_copts")
load("//xla/tsl:tsl.default.bzl", "filegroup", "get_compatible_with_portable", "if_include_google_deps")
load("//xla/tsl/mkl:build_defs.bzl", "if_onednn")
load("//xla/tsl/mkl:graph.bzl", "onednn_graph_cc_library")
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")
load(
    "//xla/tsl/platform:build_config_root.bzl",
    "if_llvm_aarch64_available",
    "if_llvm_powerpc_available",
    "if_llvm_riscv_available",
    "if_llvm_system_z_available",
    "if_llvm_x86_available",
)
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [":friends"],
    licenses = ["notice"],
)

xla_cpu_backend_access()

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
    ],
)

cc_library(
    name = "alias_info",
    hdrs = ["alias_info.h"],
    deps = [
        ":custom_fusion_configs",
        "//xla:shape_util",
        "//xla/backends/cpu/core:backend_config_proto_cc",
        "//xla/hlo/analysis:alias_info",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/status:statusor",
    ],
)

filegroup(
    name = "xla_cpu_runtime_hdrs",
    srcs = [
        "alignment.h",
        "buffer_allocation_info.h",
    ],
    visibility = internal_visibility([":friends"]),
)

cc_library(
    name = "alignment",
    hdrs = ["alignment.h"],
    visibility = internal_visibility([":friends"]),
    deps = ["@eigen_archive//:eigen3"],
)

cc_library(
    name = "buffer_allocation_info",
    hdrs = ["buffer_allocation_info.h"],
    visibility = internal_visibility([":friends"]),
)

cc_library(
    name = "cpu_compiler_pure",
    srcs = [
        "cpu_compiler.cc",
    ],
    hdrs = [
        "cpu_compiler.h",
    ],
    copts = tsl_copts(),
    visibility = internal_visibility([":friends"]),
    deps = [
        ":alias_info",
        ":alignment",
        ":constant_allocation",
        ":custom_fusion_configs",
        ":export_hlo",
        ":target_machine_options",
        ":ynn_support",
        "//xla:comparison_util",
        "//xla:literal_pool",
        "//xla:shape_pool",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu/codegen:builtin_definition_generator",
        "//xla/backends/cpu/codegen:execution_engine",
        "//xla/backends/cpu/codegen:ir_compiler",
        "//xla/backends/cpu/codegen:jit_compiler",
        "//xla/backends/cpu/codegen:kernel_api_ir_builder",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/core:backend_config_proto_cc",
        "//xla/backends/cpu/core:cpu_options",
        "//xla/backends/cpu/core:metrics",
        "//xla/backends/cpu/executable:executable_proto_cc",
        "//xla/backends/cpu/hlo/utils:cpu_float_support",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",  # buildcleaner: keep (registers thunk serializers used by Export)
        "//xla/backends/cpu/runtime:thunk_proto_cc_impl",  # buildcleaner: keep (registers thunk serializers used by Export)
        "//xla/backends/cpu/runtime:thunk_proto_serdes",  # buildcleaner: keep (registers thunk serializers used by Export)
        "//xla/backends/cpu/thunk_emitter",
        "//xla/backends/cpu/transforms:conv_canonicalization",
        "//xla/backends/cpu/transforms:cpu_instruction_fusion",
        "//xla/backends/cpu/transforms:cpu_layout_assignment",
        "//xla/backends/cpu/transforms:cpu_multi_output_fusion",
        "//xla/backends/cpu/transforms:embedded_while_loop_unroller",
        "//xla/backends/cpu/transforms:fusion_wrapper",
        "//xla/backends/cpu/transforms:library_rewriter",
        "//xla/backends/cpu/transforms:parallel_task_assignment",
        "//xla/backends/cpu/transforms:small_while_loop_hoisting_pass",
        "//xla/backends/cpu/transforms/collectives:all_reduce_combiner",
        "//xla/hlo/analysis:hlo_ordering",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/pass:hlo_pass",
        "//xla/hlo/pass:hlo_pass_pipeline",
        "//xla/hlo/transforms:call_inliner",
        "//xla/hlo/transforms:change_op_data_type",
        "//xla/hlo/transforms:control_dep_rewriter",
        "//xla/hlo/transforms:copy_insertion",
        "//xla/hlo/transforms:dynamic_padder",
        "//xla/hlo/transforms:layout_assignment",
        "//xla/hlo/transforms:literal_canonicalizer",
        "//xla/hlo/transforms:nullary_function_wrap_inliner",
        "//xla/hlo/transforms:operand_upcaster",
        "//xla/hlo/transforms:propagate_call_metadata",
        "//xla/hlo/transforms:shape_canonicalizer",
        "//xla/hlo/transforms:sharding_propagation",
        "//xla/hlo/transforms:sharding_remover",
        "//xla/hlo/transforms:strip_memory_placement_annotations",
        "//xla/hlo/transforms:topk_rewriter",
        "//xla/hlo/transforms:while_loop_invariant_code_motion",
        "//xla/hlo/transforms:while_loop_trip_count_annotator",
        "//xla/hlo/transforms/collectives:all_gather_combiner",
        "//xla/hlo/transforms/collectives:all_reduce_promotion",
        "//xla/hlo/transforms/collectives:all_to_all_decomposer",
        "//xla/hlo/transforms/collectives:async_collective_custom_call_rewriter",
        "//xla/hlo/transforms/collectives:async_collective_replacer",
        "//xla/hlo/transforms/collectives:collective_permute_cse",
        "//xla/hlo/transforms/expanders:batched_gather_scatter_normalizer",
        "//xla/hlo/transforms/expanders:batchnorm_expander",
        "//xla/hlo/transforms/expanders:bitcast_dtypes_expander",
        "//xla/hlo/transforms/expanders:cholesky_expander",
        "//xla/hlo/transforms/expanders:comparison_expander",
        "//xla/hlo/transforms/expanders:dot_decomposer",
        "//xla/hlo/transforms/expanders:dynamic_index_splitter",
        "//xla/hlo/transforms/expanders:eigh_expander",
        "//xla/hlo/transforms/expanders:elementary_function_expander",
        "//xla/hlo/transforms/expanders:gather_expander",
        "//xla/hlo/transforms/expanders:logistic_expander",
        "//xla/hlo/transforms/expanders:map_inliner",
        "//xla/hlo/transforms/expanders:optimization_barrier_expander",
        "//xla/hlo/transforms/expanders:permutation_sort_expander",
        "//xla/hlo/transforms/expanders:qr_expander",
        "//xla/hlo/transforms/expanders:reduce_decomposer",
        "//xla/hlo/transforms/expanders:reshape_decomposer",
        "//xla/hlo/transforms/expanders:rng_bit_generator_expander",
        "//xla/hlo/transforms/expanders:rng_expander",
        "//xla/hlo/transforms/expanders:scan_expander",
        "//xla/hlo/transforms/expanders:scatter_expander",
        "//xla/hlo/transforms/expanders:scatter_simplifier",
        "//xla/hlo/transforms/expanders:select_and_scatter_expander",
        "//xla/hlo/transforms/expanders:shuffle_expander",
        "//xla/hlo/transforms/expanders:stochastic_convert_decomposer",
        "//xla/hlo/transforms/expanders:triangular_solve_expander",
        "//xla/hlo/transforms/simplifiers:algebraic_simplifier",
        "//xla/hlo/transforms/simplifiers:batch_dot_simplification",
        "//xla/hlo/transforms/simplifiers:broadcast_canonicalizer",
        "//xla/hlo/transforms/simplifiers:conditional_canonicalizer",
        "//xla/hlo/transforms/simplifiers:conditional_simplifier",
        "//xla/hlo/transforms/simplifiers:conditional_to_select",
        "//xla/hlo/transforms/simplifiers:convolution_group_converter",
        "//xla/hlo/transforms/simplifiers:dynamic_dimension_simplifier",
        "//xla/hlo/transforms/simplifiers:flatten_call_graph",
        "//xla/hlo/transforms/simplifiers:float_normalization",
        "//xla/hlo/transforms/simplifiers:gather_simplifier",
        "//xla/hlo/transforms/simplifiers:gemv_rewriter",
        "//xla/hlo/transforms/simplifiers:hlo_computation_deduplicator",
        "//xla/hlo/transforms/simplifiers:hlo_constant_folding",
        "//xla/hlo/transforms/simplifiers:hlo_cse",
        "//xla/hlo/transforms/simplifiers:hlo_dce",
        "//xla/hlo/transforms/simplifiers:hlo_memory_scheduler",
        "//xla/hlo/transforms/simplifiers:optimize_input_output_buffer_alias",
        "//xla/hlo/transforms/simplifiers:recognize_reduce_window",
        "//xla/hlo/transforms/simplifiers:reduce_window_resizer",
        "//xla/hlo/transforms/simplifiers:reduce_window_rewriter",
        "//xla/hlo/transforms/simplifiers:reshape_mover",
        "//xla/hlo/transforms/simplifiers:result_caster",
        "//xla/hlo/transforms/simplifiers:simplify_fp_conversions",
        "//xla/hlo/transforms/simplifiers:sort_simplifier",
        "//xla/hlo/transforms/simplifiers:sub_byte_normalization",
        "//xla/hlo/transforms/simplifiers:transpose_folding",
        "//xla/hlo/transforms/simplifiers:tree_reduction_rewriter",
        "//xla/hlo/transforms/simplifiers:tuple_simplifier",
        "//xla/hlo/transforms/simplifiers:while_loop_constant_sinking",
        "//xla/hlo/transforms/simplifiers:while_loop_simplifier",
        "//xla/hlo/transforms/simplifiers:zero_sized_hlo_elimination",
        "//xla/service:buffer_assignment",
        "//xla/service:call_graph",
        "//xla/service:compiled_module",
        "//xla/service:compiler",
        "//xla/service:cpu_gpu_shape_verifier",
        "//xla/service:dump",
        "//xla/service:dynamic_dimension_inference",
        "//xla/service:executable",
        "//xla/service:float_support",
        "//xla/service:hlo_cost_analysis",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_proto_cc",
        "//xla/service:hlo_verifier",
        "//xla/service:llvm_compiler",
        "//xla/service:logical_buffer",
        "//xla/service:multi_module_driver",
        "//xla/service:slow_operation_alarm",
        "//xla/service:xla_transform",
        "//xla/service/cpu:cpu_aot_compilation_result",
        "//xla/service/cpu:cpu_aot_loader",
        "//xla/service/cpu:cpu_executable",
        "//xla/service/cpu:dot_op_emitter",
        "//xla/service/cpu:function_library_loader",
        "//xla/service/cpu:orc_function_library_loader",
        "//xla/service/llvm_ir:llvm_command_line_options",
        "//xla/service/llvm_ir:llvm_util",
        "//xla/service/spmd:spmd_partitioner",
        "//xla/service/spmd/shardy:constants",
        "//xla/service/spmd/shardy:shardy_xla_pass",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/host:host_platform_id",
        "//xla/tsl/concurrency:executor",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Linker",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:Object",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@tsl//tsl/platform:logging",
        "@tsl//tsl/platform:platform_port",
        "@tsl//tsl/profiler/lib:traceme",
        "@tsl//tsl/profiler/lib:traceme_encode",
    ] + if_llvm_aarch64_available([
        "@llvm-project//llvm:AArch64CodeGen",  # fixdeps: keep
    ]) + if_llvm_powerpc_available([
        "@llvm-project//llvm:PowerPCCodeGen",  # fixdeps: keep
    ]) + if_llvm_riscv_available([
        "@llvm-project//llvm:RISCVCodeGen",  # fixdeps: keep
    ]) + if_llvm_system_z_available([
        "@llvm-project//llvm:SystemZCodeGen",  # fixdeps: keep
    ]) + if_llvm_x86_available([
        "@llvm-project//llvm:X86CodeGen",  # fixdeps: keep
    ]) + if_onednn([
        "//xla/backends/cpu/libraries/onednn:onednn_float_support",
        "//xla/backends/cpu/transforms:onednn_contraction_rewriter",
        "//xla/backends/cpu/transforms:onednn_ops_rewriter",
    ]),
)

cc_library(
    # The old target name will still be used so that dependencies won't break.
    # In the future, dependencies should be cleaned up and relinked to the above
    # target if registration is not necessary.
    name = "cpu_compiler",
    srcs = ["cpu_compiler_registerer.cc"],
    hdrs = [
        "cpu_compiler.h",
    ],
    visibility = internal_visibility([":friends"]),
    deps = [
        ":cpu_compiler_pure",
        "//xla:util",
        "//xla/backends/cpu/codegen:ir_compiler",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/executable:executable_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:buffer_assignment",
        "//xla/service:compiled_module",
        "//xla/service:compiler",
        "//xla/service:executable",
        "//xla/service:hlo_cost_analysis",
        "//xla/service:hlo_proto_cc",
        "//xla/service:llvm_compiler",
        "//xla/service/cpu:cpu_aot_compilation_result",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/host:host_platform_id",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
    ] + if_include_google_deps(
        xla_internal(["//xla/backends/cpu/google:export_hlo"]),
    ),
    alwayslink = True,  # Contains compiler registration
)

xla_test(
    name = "cpu_compiler_test",
    srcs = ["cpu_compiler_test.cc"],
    backends = [
        "cpu",
    ],
    test_cpu_fast_compile = True,
    deps = [
        ":cpu_compiler",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:buffer_assignment",
        "//xla/service:hlo_module_config",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/lib/monitoring:collected_metrics",
        "//xla/tsl/lib/monitoring:collection_registry",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform",
    ],
)

xla_cc_test(
    name = "cpu_compiler_internals_test",
    srcs = ["cpu_compiler_internals_test.cc"],
    deps = [
        ":cpu_compiler_pure",
        "//xla:comparison_util",
        "//xla/backends/cpu/core:cpu_options",
        "//xla/backends/cpu/runtime:collective_thunk",
        "//xla/backends/cpu/runtime:kernel_thunk",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/thunk_emitter",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:executable",
        "//xla/service:llvm_compiler",
        "//xla/service/cpu:cpu_executable",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Support",
    ],
)

cc_library(
    name = "custom_fusion_configs",
    hdrs = ["custom_fusion_configs.h"],
    deps = [
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "buffer_allocation_info_util",
    srcs = ["buffer_allocation_info_util.cc"],
    hdrs = ["buffer_allocation_info_util.h"],
    visibility = internal_visibility([":friends"]),
    deps = [
        ":buffer_allocation_info",
        "//xla:shape_util",
        "//xla/hlo/ir:hlo",
        "//xla/service:buffer_assignment",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "export_hlo",
    hdrs = ["export_hlo.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla/hlo/ir:hlo",
        "//xla/service/cpu:executable_proto_cc",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "ffi",
    hdrs = ["ffi.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//xla/ffi",
        "//xla/ffi/api:c_api",
        "//xla/ffi/api:c_api_internal",
    ],
)

onednn_graph_cc_library(
    name = "onednn_emitter",
    srcs = ["onednn_emitter.cc"],
    hdrs = ["onednn_emitter.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":onednn_fusion",
        ":onednn_support",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/runtime:dot_dims",
        "//xla/backends/cpu/runtime/onednn:onednn_interop",
        "//xla/hlo/ir:hlo",
        "//xla/tsl/mkl:onednn",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
    ],
)

onednn_graph_cc_library(
    name = "onednn_fusion",
    hdrs = ["onednn_fusion.h"],
    compatible_with = get_compatible_with_portable(),
    deps = ["//xla/tsl/mkl:onednn"],
)

onednn_graph_cc_library(
    name = "onednn_support",
    srcs = ["onednn_support.cc"],
    hdrs = ["onednn_support.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/libraries/onednn:onednn_util",
        "//xla/backends/cpu/runtime:dot_dims",
        "//xla/hlo/ir:hlo",
        "//xla/tsl/mkl:onednn",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@tsl//tsl/platform:platform_port",
    ],
)

# TODO: b/467367981, this is deprecated and should be removed.
tf_proto_library(
    name = "xnn_fusion_options_proto",
    srcs = ["xnn_fusion_options.proto"],
)

cc_library(
    name = "ynn_emitter",
    srcs = ["ynn_emitter.cc"],
    hdrs = ["ynn_emitter.h"],
    deps = [
        ":ynn_support",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/runtime:dot_dims",
        "//xla/backends/cpu/runtime/ynnpack:ynn_interop",
        "//xla/hlo/ir:hlo",
        "//xla/stream_executor:device_address",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@XNNPACK//ynnpack",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

tf_proto_library(
    name = "ynn_fusion_options_proto",
    srcs = ["ynn_fusion_options.proto"],
)

cc_library(
    name = "ynn_support",
    srcs = ["ynn_support.cc"],
    hdrs = ["ynn_support.h"],
    deps = [
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu/runtime:dot_dims",
        "//xla/backends/cpu/runtime/ynnpack:ynn_interop",
        "//xla/hlo/ir:hlo",
        "//xla/service:pattern_matcher",
        "//xla/tsl/platform:statusor",
        "@XNNPACK//ynnpack",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "target_machine_options",
    srcs = ["target_machine_options.cc"],
    hdrs = ["target_machine_options.h"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "//xla:util",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu/codegen:cpu_features",
        "//xla/service/cpu:executable_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
        "@tsl//tsl/platform:platform_port",
    ],
)

xla_cc_test(
    name = "target_machine_options_test",
    srcs = ["target_machine_options_test.cc"],
    deps = [
        ":target_machine_options",
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/service/cpu:executable_proto_cc",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
        "@tsl//tsl/platform:platform_port",
    ],
)

cc_library(
    name = "constant_allocation",
    srcs = ["constant_allocation.cc"],
    hdrs = ["constant_allocation.h"],
    deps = [
        "//xla:literal",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:buffer_assignment",
        "//xla/stream_executor:device_address",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)
