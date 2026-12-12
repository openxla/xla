/* Copyright 2022 The OpenXLA Authors.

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

#ifndef XLA_PYTHON_IFRT_COMPILER_H_
#define XLA_PYTHON_IFRT_COMPILER_H_

#include <memory>
#include <optional>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/executable.h"
#include "xla/python/ifrt/executable_serdes.h"
#include "xla/python/ifrt/program.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/serdes.h"
#include "xla/python/ifrt/topology.h"
#include "xla/tsl/concurrency/future.h"

namespace xla {
namespace ifrt {

// Abstract options for compiling a program and load it as `LoadedExecutable`.
// Ideally, compile options should be present in the program being compiled to
// help static checking and completeness. This option structure is to express
// legacy compilation options that are not included in the program.
struct CompileOptions : RTTIExtends<CompileOptions, Serializable> {
  static char ID;  // NOLINT

  // When executing the program with `LoadedExecutable::ExecuteBundle()`, apply
  // `Bundle::Slice()` to the execution output. If `std::nullopt`, the output is
  // a single `Bundle` containing all output values. The sum of the slice sizes
  // must match the number of output values.
  std::optional<std::vector<int>> outputs_bundle_slice_sizes;
};

// Represents a compiler that creates an `Executable` that can run a computation
// on devices.
//
// Users are required to keep the compiler and the client alive until all
// executables produced by the compiler are destroyed. Note that this means they
// also have to wait for all executable futures to become ready before shutdown.
//
// TODO(hyeontaek): All `Compiler` methods should take target information such
// as "Platform" or "Topology" that is not tied to a real hardware allocation,
// and return unloaded objects only. `Client` should take over the role of
// loading of compiled objects into the target low-level runtime and hardware to
// ready the them for execution. This will enable ahead-of-time compilation,
// better separation between compilation, loading, and serialization and
// deserialization.
class Compiler : public RTTIExtends<Compiler, RTTIRoot> {
 public:
  // TODO(hyeontaek): Move executable loading to `Client`.
  absl::StatusOr<ExecutableRef> Compile(
      std::unique_ptr<Program> program,
      std::unique_ptr<CompileOptions> options) {
    return absl::UnimplementedError(
        "Compile returning ExecutableRef is not implemented.");
  }

  virtual tsl::Future<ExecutableRef> Compile(
      std::unique_ptr<Program> program, const Topology& topology,
      std::unique_ptr<CompileOptions> options) = 0;

  virtual tsl::Future<LoadedExecutableRef> CompileAndLoad(
      std::unique_ptr<Program> program,
      std::unique_ptr<CompileOptions> options) = 0;

  // Checks if an executable version is compatible if the executable would be
  // loaded onto specified `devices`.
  virtual absl::Status IsExecutableVersionCompatible(
      const ExecutableVersion& executable_version,
      const DeviceListRef& devices) const = 0;

  // Deserializes a serialized executable as produced by
  // `LoadedExecutable::Serialize()`. The compatibility of `serialized` is
  // implementation specific.
  // TODO(hyeontaek): Move executable loading to `Client`. Then, the user can
  // use standard IFRT deserialization instead of this custom deserialization
  // function.
  virtual tsl::Future<LoadedExecutableRef> DeserializeLoadedExecutable(
      const absl::Cord& serialized,
      absl_nullable std::unique_ptr<DeserializeExecutableOptions> options) = 0;

  // Loads an executable from the runtime's persistent compilation cache using
  // `cache_key`, an opaque non-empty binary handle (not required to be UTF-8;
  // format and lifetime are implementation-specific) from `GetCacheKey()`.
  // Implementations must validate compatibility with the runtime/compiler ABI,
  // platform, and target devices; `options == nullptr` uses implementation
  // defaults (or fails with `INVALID_ARGUMENT` if options are required).
  // Error codes: `NOT_FOUND` (missing, evicted, or lacking reload metadata),
  // `FAILED_PRECONDITION` (cache unavailable or ABI mismatch),
  // `INVALID_ARGUMENT` (empty/malformed key or missing/incompatible `options`),
  // `UNIMPLEMENTED` (unsupported by runtime or requested `options` such as
  // `loaded_host_callbacks`). Same trusted-input boundary as
  // `DeserializeLoadedExecutable()`: never pass untrusted keys or cache data.
  // TODO(hyeontaek): Move executable loading to `Client`.
  virtual tsl::Future<LoadedExecutableRef> LoadCachedExecutable(
      absl::string_view cache_key,
      absl_nullable std::unique_ptr<DeserializeExecutableOptions> options) {
    return absl::UnimplementedError("LoadCachedExecutable is not implemented.");
  }

  static char ID;  // NOLINT
};

}  // namespace ifrt
}  // namespace xla

#endif  // XLA_PYTHON_IFRT_COMPILER_H_
