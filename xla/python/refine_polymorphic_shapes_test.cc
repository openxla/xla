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
#include "xla/tsl/platform/test.h"

#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "llvm/Support/raw_ostream.h"
#include "xla/python/refine_polymorphic_shapes.h"

namespace xla {
namespace {

TEST(RefinePolymorphicShapesTest, RejectsNonStringErrorMessage) {
  constexpr char kModule[] = R"mlir(
module {
  func.func @main() {
    %pred = stablehlo.constant dense<true> : tensor<i1>
    stablehlo.custom_call @shape_assertion(%pred) {has_side_effect = true, error_message = 7 : i32} : (tensor<i1>) -> ()
    return
  }
}
)mlir";
  llvm::raw_null_ostream output;
  absl::Status status = RefinePolymorphicShapes(
      kModule, output, /*enable_shape_assertions=*/true,
      /*validate_static_shapes=*/true, /*enable_shardy=*/false);
  EXPECT_FALSE(status.ok());
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "expects error_message to be a string"))
      << status;
}

}  // namespace
}  // namespace xla
