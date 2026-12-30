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

#ifndef XLA_TPU_CTL_TRANSFORMS_EXPORT_TO_STABLEHLO_H_
#define XLA_TPU_CTL_TRANSFORMS_EXPORT_TO_STABLEHLO_H_

#include <memory>

namespace mlir {
class OpPassManager;
class Pass;
}  // namespace mlir

namespace xla::tpu_ctl {

// Creates a pass that lowers all xla_tpu_ctl operations into StableHLO and func
// operations carrying XLA:TPU frontend attributes.
std::unique_ptr<mlir::Pass> createExportToStablehloPass();

// Registers the --xla-tpu-ctl-export-to-stablehlo pass.
void registerExportToStablehloPass();

// Appends the xla_tpu_ctl export pass to `pm`.
void addXlaTpuCtlExportPipeline(mlir::OpPassManager& pm);

}  // namespace xla::tpu_ctl

#endif  // XLA_TPU_CTL_TRANSFORMS_EXPORT_TO_STABLEHLO_H_
