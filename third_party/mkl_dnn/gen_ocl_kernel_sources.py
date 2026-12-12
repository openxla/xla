#!/usr/bin/env python3
#
# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
r"""Generates the embedded OpenCL kernel and header sources for oneDNN.

This is a port of oneDNN's CMake processing: src/gpu/intel/CMakeLists.txt
selects the files, cmake/gen_gpu_kernel_list.cmake writes ocl_kernel_list.cpp
and cmake/gen_gpu_kernel.cmake turns each file into a C++ string. Files are
embedded without expanding includes; oneDNN resolves them at run time from the
header table. Each output is written to src/gpu/intel under --out with the
same file name CMake uses, which is what the Bazel macro in build_defs_gpu.bzl
expects.

Each kernel is minified and split into one raw string per line. For example,
src/gpu/intel/sum/simple.cl becomes src/gpu/intel/sum_simple_kernel.cpp:

  namespace dnnl {
  namespace impl {
  namespace gpu {
  namespace intel {
  const char *sum_simple_kernel = R"==(/*****...*****)==""\n"
  ...
  R"==(#include "gpu/intel/include/custom_types.h")==""\n"
  R"==(__kernel void simple_sum()==""\n"
  ...
  R"==()==";
  }
  }
  }
  }

Each header is embedded the same way under a _header name. For example,
src/gpu/intel/include/types_interop.h becomes
src/gpu/intel/include_types_interop_header.cpp:

  ...
  const char *include_types_interop_header = R"==(/*****...*****)==""\n"
  ...
  R"==(#ifndef GPU_INTEL_INCLUDE_TYPES_INTEROP_H)==""\n"
  ...

ocl_kernel_list.cpp declares every string and maps each kernel name to its
file and each header path to its header:

  extern const char *binary_simple_kernel;
  ...
  extern const char *gpu_intel_dynamic_scale_kernel;
  ...
  extern const char *sum_simple_kernel;
  ...
  extern const char *include_types_interop_header;
  ...
  const char *get_kernel_source(const char *name) {
      static const std::unordered_map<std::string, const char *> kernel_list
              = {
          { "simple_binary", binary_simple_kernel },
          ...
          { "simple_sum", sum_simple_kernel },
          ... };
  ...
  const char *get_kernel_header(const std::string &name) {
      static const std::unordered_map<std::string, const char *>
              kernel_header_list
              = {
          ...
          {"gpu/intel/include/types_interop.h", include_types_interop_header},
          ... };

The genrule passes the kernels and headers it declares as arguments, and the
script sorts them by full path, the order of CMake's file(GLOB_RECURSE)
command. The globs in mkldnn_v1_async.BUILD are the only place that selects
the files, as src/gpu/intel/CMakeLists.txt does for CMake.

IMPORTANT: When oneDNN is upgraded, compare cmake/gen_gpu_kernel.cmake,
cmake/gen_gpu_kernel_list.cmake and the kernel section of
src/gpu/intel/CMakeLists.txt with the previous release. If they changed, update
this script, or the globs in mkldnn_v1_async.BUILD for a change in the file
selection. Then build the same oneDNN release with CMake (Release or
RelWithDebInfo) and check that every Bazel output is byte-identical to the
CMake file of the same symbol name.

Usage:
  gen_ocl_kernel_sources.py --in=<src/gpu/intel/ocl_kernel_list.cpp.in>
      --out=<dir> <.cl, .h and .hxx files>...
"""

import os
import re
import sys

OCL_IMPL_DIR = "src/gpu/intel"

# CMake minifies unless DNNL_DEV_MODE is set or the build type is Debug. Bazel
# always uses the Release behaviour.
MINIFY = True

# Windows limits string literals to this many bytes; oneDNN's CMake enforces it
# on every platform.
_MAX_LITERAL_LEN = 65535

_KERNEL_PATTERN = re.compile(r"kernel[ \n]+void[ \n]+([a-z0-9_]+)")

# The variable references that CMake's configure_file command replaces.
_CONFIGURE_VAR_PATTERN = re.compile(r"@([A-Za-z_0-9/.+-]+)@")

# The other forms configure_file expands without @ONLY: ${VAR}, $ENV{VAR},
# $CACHE{VAR} and #cmakedefine lines. This script does not support them.
_UNSUPPORTED_CONFIGURE_PATTERN = re.compile(
    r"\$(?:ENV|CACHE)?\{|#[ \t]*cmakedefine"
)


def _read(path):
  # Latin-1 without newline translation keeps the bytes, like CMake's
  # file(READ) command.
  with open(path, encoding="latin-1", newline="") as f:
    return f.read()


def _write(path, content):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "w", encoding="latin-1", newline="") as f:
    f.write(content)


def _path_under_src(path):
  """Returns the part of path after its last /src/, as CMake computes it."""
  return re.sub(r".*/src/(.*)", r"\1", path)


def _name_and_ext(path):
  """Splits a file name at its first dot.

  Matches the NAME_WE and EXT modes of CMake's get_filename_component.
  """
  base = os.path.basename(path)
  dot = base.find(".")
  return (base, "") if dot < 0 else (base[:dot], base[dot:])


def _symbol_stem(path):
  """Returns the symbol name CMake derives from a kernel or header path.

  The name is the path under src/gpu/intel without its extension, with "/"
  replaced by "_", e.g. sum/simple.cl gives sum_simple. Files directly in
  src/gpu/intel keep a gpu_intel_ prefix, as in CMake, e.g. dynamic_scale.cl
  gives gpu_intel_dynamic_scale. build_defs_gpu.bzl repeats this rule to
  declare the outputs.
  """
  full_dir = os.path.dirname(_path_under_src(path))
  rel_dir = re.sub(r"gpu/intel/(.*)", r"\1", full_dir)
  return (rel_dir + "_" + _name_and_ext(path)[0]).replace("/", "_")


def _minify(text):
  """Applies the four regex replacements of gen_gpu_kernel.cmake, in order."""

  # Removes C++ style comments.
  text = re.sub(r"//[^\n]*\n", "\n", text)
  # Removes repeated whitespaces.
  text = re.sub(r" +", " ", text)
  # Removes leading whitespaces. The previous step leaves at most one space
  # at the start of a line.
  text = text.replace("\n ", "\n")
  # Removes empty lines.
  return re.sub(r"\n+", "\n", text)


def _embed(path):
  """Returns the C++ source that gen_gpu_kernel.cmake writes for path."""
  text = _read(path)
  if MINIFY or len(text) > _MAX_LITERAL_LEN:
    text = _minify(text)
  if len(text) > _MAX_LITERAL_LEN:
    sys.exit(
        "Windows requires string literals to fit in 65535 bytes. "
        "Please split {}.".format(path)
    )

  # Splits the text into one raw string per line. Each newline closes the
  # current raw string and opens the next one. The format string below opens
  # the first string and closes the last.
  text = text.replace("\n", ')==""\\n"\nR"==(')

  ext = _name_and_ext(path)[1]
  if ext == ".cl":
    suffix = "kernel"
  elif ext in (".h", ".hxx"):
    suffix = "header"
  else:
    sys.exit("Unknown file extensions: {}".format(ext))

  content = 'const char *{}_{} = R"==({})==";'.format(
      _symbol_stem(path), suffix, text
  )
  for namespace in ("intel", "gpu", "impl", "dnnl"):
    content = "namespace {} {{\n{}\n}}".format(namespace, content)
  return content


def _parse_kernels(ker_name, ker_path):
  """Returns the kernel names defined in a .cl file.

  Port of the parse_kernels function in cmake/gen_gpu_kernel_list.cmake.
  """
  # CMake treats a semicolon as a list separator. Its regex match reads the file
  # as a list and joins the items back without them, so the semicolons are
  # removed here too. This does not change the kernel names in any current file.
  contents = _read(ker_path).replace(";", "")
  kernels = _KERNEL_PATTERN.findall(contents)
  if ker_name.startswith("ref_"):
    for k in kernels:
      if not k.startswith("ref_"):
        sys.exit(
            "Incorrect OpenCL kernel name: {} in {}. All kernels in ref_*.cl "
            'files must be prefixed with "ref_".'.format(k, ker_path)
        )
  return kernels


def _gen_kernel_list(template, target, kernels, headers):
  """Writes ocl_kernel_list.cpp from its template.

  Port of the gen_gpu_kernel_list function in cmake/gen_gpu_kernel_list.cmake.
  """
  ker_list_extern = ""
  ker_list_entries = ""
  unique_ker_names = set()
  for ker_path in kernels:
    ker_name = _symbol_stem(ker_path)
    cur_ker_names = _parse_kernels(ker_name, ker_path)
    for k in cur_ker_names:
      if k in unique_ker_names:
        sys.stderr.write("Warning: Kernel name is not unique: " + k + "\n")
      ker_list_entries += '\n        {{ "{}", {}_kernel }},'.format(
          k, ker_name
      )
    ker_list_extern += "\nextern const char *{}_kernel;".format(ker_name)
    unique_ker_names.update(cur_ker_names)

  ker_headers_extern = ""
  ker_header_list_entries = ""
  for header_path in headers:
    header_name = _symbol_stem(header_path)
    ker_headers_extern += "\nextern const char *{}_header;".format(header_name)
    ker_header_list_entries += '\n        {{"{}", {}_header}},'.format(
        _path_under_src(header_path), header_name
    )

  variables = {
      "KER_LIST_EXTERN": ker_list_extern,
      "KER_LIST_ENTRIES": ker_list_entries,
      "KER_HEADERS_EXTERN": ker_headers_extern,
      "KER_HEADER_LIST_ENTRIES": ker_header_list_entries,
  }
  text = _read(template)
  # CMake would replace any other variable with its value in CMake's scope,
  # which this script does not know. Failing here keeps a stale port from
  # building and then missing a kernel or header at run time.
  unknown = sorted(set(_CONFIGURE_VAR_PATTERN.findall(text)) - variables.keys())
  if unknown:
    sys.exit(
        "{} uses variables that gen_ocl_kernel_sources.py does not set: {}. "
        "Update the script to match cmake/gen_gpu_kernel_list.cmake.".format(
            template, ", ".join(unknown)
        )
    )
  unsupported = _UNSUPPORTED_CONFIGURE_PATTERN.search(text)
  if unsupported:
    sys.exit(
        "{}:{} uses {}, which gen_ocl_kernel_sources.py does not expand. "
        "Update the script to match cmake/gen_gpu_kernel_list.cmake.".format(
            template,
            text.count("\n", 0, unsupported.start()) + 1,
            unsupported.group(0),
        )
    )
  content = _CONFIGURE_VAR_PATTERN.sub(lambda m: variables[m.group(1)], text)
  _write(target, content)


def _gen_file(out_dir, path, suffix):
  """Writes the embedded source of path to a flat file named after its symbol.

  The file goes in src/gpu/intel under out_dir, with the same name CMake
  gives it in its build directory, e.g. sum_simple_kernel.cpp.
  """
  name = _symbol_stem(path) + "_" + suffix + ".cpp"
  _write(os.path.join(out_dir, OCL_IMPL_DIR, name), _embed(path))


def parse_args(argv: list[str]) -> tuple[dict[str, str], list[str]]:
  """Splits argv into --key=value flags and the input files."""
  flags = {}
  files = []
  for arg in argv:
    if arg.startswith("--"):
      k, v = arg.split("=", 1)
      flags[k] = v
    else:
      files.append(arg)

  return flags, files


def main():
  flags, files = parse_args(sys.argv[1:])

  # Makes the paths absolute, so the "/src/" pattern for names always matches.
  template = os.path.abspath(os.path.expanduser(flags["--in"]))
  out_dir = os.path.expanduser(flags["--out"])

  # The genrule passes all of its inputs, the template too. Sorting by full
  # path gives the order of CMake's GLOB_RECURSE.
  kernels = []
  headers = []
  for path in sorted(os.path.abspath(f) for f in files):
    if path == template:
      continue
    if path.endswith(".cl"):
      kernels.append(path)
    elif path.endswith((".h", ".hxx")):
      headers.append(path)
    else:
      sys.exit("Unexpected input file: {}".format(path))

  # The kernel list holds the header table oneDNN uses to resolve includes at
  # run time, so it is built from the same headers that are embedded below.
  target = os.path.join(out_dir, OCL_IMPL_DIR, "ocl_kernel_list.cpp")
  _gen_kernel_list(template, target, kernels, headers)
  for header_path in headers:
    _gen_file(out_dir, header_path, "header")
  for ker_path in kernels:
    _gen_file(out_dir, ker_path, "kernel")


if __name__ == "__main__":
  main()
