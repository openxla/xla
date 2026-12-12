load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/tensorflow:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

exports_files(
    ["LICENSE"],
    visibility = ["//visibility:public"],
)

py_binary(
    name = "gen_ocl_kernel_sources",
    srcs = ["gen_ocl_kernel_sources.py"],
    type_checking = False,
    visibility = [
        "@onednn_async//:__subpackages__",
    ],
)
