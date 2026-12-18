/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/stream_executor/gpu/asm_compiler.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "llvm/Support/Error.h"
#include "clang/Driver/OffloadBundler.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"

namespace stream_executor {

absl::StatusOr<std::vector<uint8_t>> BundleGpuAsm(
    std::vector<HsacoImage> images) {
  clang::OffloadBundlerConfig config;
  config.FilesType = "o";
  // Keep bundling uncompressed, matching the previous clang-offload-bundler
  // CLI invocation: compression emits CCOB v3 bundles that older HIP
  // runtimes may reject, and requires LLVM to have been built with
  // zlib/zstd support.
  config.InputFileNames.push_back("/dev/null");
  std::vector<std::string> raw_targets = {"host-x86_64-unknown-linux-gnu"};

  // Write images to temporary files.
  std::vector<std::string> image_paths;
  auto env = tsl::Env::Default();
  for (const HsacoImage& img : images) {
    std::string img_path;
    if (!env->LocalTempFilename(&img_path)) {
      return absl::InternalError(
          "Could not get temporary filenames for images.");
    }
    ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(
        env, img_path, std::string(img.bytes.begin(), img.bytes.end())));
    VLOG(2) << "image written to " << img_path;
    config.InputFileNames.push_back(img_path);
    // Empty <env> is the extra '-' before gfx (hip-amdgcn-amd-amdhsa--gfx...).
    raw_targets.push_back("hip-amdgcn-amd-amdhsa--" + img.gfx_arch);
    image_paths.push_back(std::move(img_path));
  }
  absl::Cleanup image_files_cleaner = [&image_paths] {
    for (const auto& path : image_paths) {
      CHECK_OK(tsl::Env::Default()->DeleteFile(path));
    }
  };

  // Standardize the target names the same way the clang-offload-bundler CLI
  // does before bundling (fills in the implicit empty <env> field etc).
  for (const std::string& target : raw_targets) {
    config.TargetNames.push_back(
        clang::OffloadTargetInfo(target, config).str());
  }
  // The host target is always the first input/target above.
  config.HostInputIndex = 0;

  // Prepare temorary result file.
  std::string result_path;
  if (!env->LocalTempFilename(&result_path)) {
    return absl::InternalError(
        "Could not get temporary filename for fatbin result.");
  }
  absl::Cleanup result_file_cleaner = [&result_path] {
    // This file may never be created, so the failure to delete it should not
    // propagate to TF.
    tsl::Env::Default()->DeleteFile(result_path).IgnoreError();
  };
  config.OutputFileNames.push_back(result_path);

  if (llvm::Error err = clang::OffloadBundler(config).BundleFiles()) {
    return absl::InternalError(llvm::toString(std::move(err)));
  }

  // Read in the result and return it as a byte vector.
  std::string result_blob;
  ABSL_RETURN_IF_ERROR(
      tsl::ReadFileToString(tsl::Env::Default(), result_path, &result_blob));
  return std::vector<uint8_t>(result_blob.begin(), result_blob.end());
}

}  // namespace stream_executor
