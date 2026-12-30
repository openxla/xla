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

#include "xla/tpu_ctl/ir/xla_tpu_ctl_dialect.h"

#include "llvm/ADT/TypeSwitch.h"               // IWYU pragma: keep
#include "mlir/IR/DialectImplementation.h"     // IWYU pragma: keep
#include "xla/tpu_ctl/ir/xla_tpu_ctl_attrs.h"  // IWYU pragma: keep
#include "xla/tpu_ctl/ir/xla_tpu_ctl_dialect.cc.inc"

#define GET_ATTRDEF_CLASSES
#include "xla/tpu_ctl/ir/xla_tpu_ctl_attrs.cc.inc"
#include "xla/tpu_ctl/ir/xla_tpu_ctl_enums.cc.inc"

namespace xla::tpu_ctl {

void XlaTpuCtlDialect::initialize() {}

}  // namespace xla::tpu_ctl
