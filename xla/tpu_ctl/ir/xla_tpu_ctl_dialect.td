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

#ifndef XLA_TPU_CTL_IR_XLA_TPU_CTL_DIALECT_TD
#define XLA_TPU_CTL_IR_XLA_TPU_CTL_DIALECT_TD

include "mlir/IR/DialectBase.td"

def XlaTpuCtlDialect : Dialect {
  let name = "xla_tpu_ctl";
  let description = [{
    Structured XLA:TPU control dialect encoding pipeline regions, fusion
    regions, memory space placement constraints, and layout constraints over
    ranked StableHLO tensors.
  }];
  let cppNamespace = "::xla::tpu_ctl";

  let hasAttributes = 1;
  let useStrictPropertiesInAssemblyFormat = 1;
  let useDefaultOperationRegistration = 1;
  let hasInitializer = 1;
}

#endif  // XLA_TPU_CTL_IR_XLA_TPU_CTL_DIALECT_TD
