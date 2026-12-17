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

#ifndef XLA_TPU_CTL_IR_XLA_TPU_CTL_OPS_H_
#define XLA_TPU_CTL_IR_XLA_TPU_CTL_OPS_H_

#include <cstdint>   // IWYU pragma: keep
#include <optional>  // IWYU pragma: keep

#include "mlir/Bytecode/BytecodeOpInterface.h"      // IWYU pragma: keep
#include "mlir/IR/Attributes.h"                     // IWYU pragma: keep
#include "mlir/IR/Block.h"                          // IWYU pragma: keep
#include "mlir/IR/BuiltinAttributes.h"              // IWYU pragma: keep
#include "mlir/IR/BuiltinTypes.h"                   // IWYU pragma: keep
#include "mlir/IR/Dialect.h"                        // IWYU pragma: keep
#include "mlir/IR/OpDefinition.h"                   // IWYU pragma: keep
#include "mlir/IR/OpImplementation.h"               // IWYU pragma: keep
#include "mlir/IR/Region.h"                         // IWYU pragma: keep
#include "mlir/Interfaces/ControlFlowInterfaces.h"  // IWYU pragma: keep
#include "mlir/Interfaces/InferTypeOpInterface.h"   // IWYU pragma: keep
#include "mlir/Interfaces/SideEffectInterfaces.h"   // IWYU pragma: keep
#include "xla/tpu_ctl/ir/xla_tpu_ctl_attrs.h"       // IWYU pragma: keep
#include "xla/tpu_ctl/ir/xla_tpu_ctl_dialect.h"     // IWYU pragma: keep

#define GET_OP_CLASSES
#include "xla/tpu_ctl/ir/xla_tpu_ctl_ops.h.inc"  // IWYU pragma: export

#endif  // XLA_TPU_CTL_IR_XLA_TPU_CTL_OPS_H_
