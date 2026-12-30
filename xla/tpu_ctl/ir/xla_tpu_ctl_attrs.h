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

#ifndef XLA_TPU_CTL_IR_XLA_TPU_CTL_ATTRS_H_
#define XLA_TPU_CTL_IR_XLA_TPU_CTL_ATTRS_H_

#include <cstdint>   // IWYU pragma: keep
#include <optional>  // IWYU pragma: keep

#include "mlir/IR/Attributes.h"                    // IWYU pragma: keep
#include "mlir/IR/BuiltinAttributes.h"             // IWYU pragma: keep
#include "xla/tpu_ctl/ir/xla_tpu_ctl_dialect.h"    // IWYU pragma: keep
#include "xla/tpu_ctl/ir/xla_tpu_ctl_enums.h.inc"  // IWYU pragma: export
#define GET_ATTRDEF_CLASSES
#include "xla/tpu_ctl/ir/xla_tpu_ctl_attrs.h.inc"  // IWYU pragma: export

#endif  // XLA_TPU_CTL_IR_XLA_TPU_CTL_ATTRS_H_
