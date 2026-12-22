/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/backends/gpu/thunk_emitter/triton_call.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"

namespace xla::gpu {
namespace {

absl::StatusOr<int64_t> ExtractInt64(mlir::Attribute raw_attr,
                                     absl::string_view context_msg) {
  auto attr = mlir::dyn_cast_or_null<mlir::IntegerAttr>(raw_attr);
  if (!attr || mlir::isa<mlir::BoolAttr>(attr)) {
    return absl::InvalidArgumentError(
        absl::StrCat(context_msg, ": expected an integer attribute"));
  }
  if (attr.getValue().getBitWidth() > 64) {
    return absl::InvalidArgumentError(
        absl::StrCat(context_msg, ": integer bit width exceeds 64"));
  }
  if (attr.getType().isUnsignedInteger()) {
    uint64_t uvalue = attr.getValue().getZExtValue();
    if (uvalue > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return absl::InvalidArgumentError(
          absl::StrCat(context_msg, ": value out of int64 range"));
    }
    return static_cast<int64_t>(uvalue);
  }
  return attr.getValue().getSExtValue();
}

absl::StatusOr<int32_t> ExtractInt32(mlir::Attribute raw_attr,
                                     absl::string_view context_msg) {
  ABSL_ASSIGN_OR_RETURN(int64_t value, ExtractInt64(raw_attr, context_msg));
  if (value < std::numeric_limits<int32_t>::min() ||
      value > std::numeric_limits<int32_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat(context_msg, ": value out of int32 range"));
  }
  return static_cast<int32_t>(value);
}

}  // namespace

absl::StatusOr<TritonCall> TritonCall::Parse(absl::string_view backend_config,
                                             mlir::MLIRContext* mlir_context) {
  // TODO(slebedev): Plumb through num_ctas and enable_wrap_specialization.
  if (mlir_context == nullptr) {
    return absl::InvalidArgumentError("mlir_context must not be null");
  }
  if (absl::StripAsciiWhitespace(backend_config).empty()) {
    return absl::InvalidArgumentError(
        "Failed to parse backend_config as a dictionary attribute");
  }
  auto attrs = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
      mlir::parseAttribute(backend_config, mlir_context));
  if (!attrs) {
    return absl::InvalidArgumentError(
        "Failed to parse backend_config as a dictionary attribute");
  }

  auto get_string_attr =
      [&attrs](const char* attr_name) -> absl::StatusOr<std::string> {
    auto attr = attrs.getAs<mlir::StringAttr>(attr_name);
    if (!attr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Missing or invalid required field '", attr_name,
                       "' in backend_config: expected a string attribute"));
    }
    return attr.getValue().str();
  };

  auto get_int64_attr =
      [&attrs](const char* attr_name) -> absl::StatusOr<int64_t> {
    return ExtractInt64(
        attrs.get(attr_name),
        absl::StrCat("Missing or invalid required field '", attr_name,
                     "' in backend_config"));
  };

  auto get_int32_attr =
      [&attrs](const char* attr_name) -> absl::StatusOr<int32_t> {
    return ExtractInt32(
        attrs.get(attr_name),
        absl::StrCat("Missing or invalid required field '", attr_name,
                     "' in backend_config"));
  };

  ABSL_ASSIGN_OR_RETURN(std::string name, get_string_attr("name"));
  ABSL_ASSIGN_OR_RETURN(std::string ir, get_string_attr("ir"));
  ABSL_ASSIGN_OR_RETURN(int32_t grid_x, get_int32_attr("grid_x"));
  ABSL_ASSIGN_OR_RETURN(int32_t grid_y, get_int32_attr("grid_y"));
  ABSL_ASSIGN_OR_RETURN(int32_t grid_z, get_int32_attr("grid_z"));
  ABSL_ASSIGN_OR_RETURN(int64_t num_stages, get_int64_attr("num_stages"));
  ABSL_ASSIGN_OR_RETURN(int64_t num_warps, get_int64_attr("num_warps"));

  int64_t global_scratch_memory_size = 0;
  if (mlir::Attribute raw_attr = attrs.get("global_scratch_memory_size")) {
    ABSL_ASSIGN_OR_RETURN(
        global_scratch_memory_size,
        ExtractInt64(raw_attr,
                     "Invalid field 'global_scratch_memory_size' in "
                     "backend_config"));
  }

  bool is_tma_allowed = false;
  if (mlir::Attribute raw_attr = attrs.get("is_tma_allowed")) {
    auto attr = mlir::dyn_cast<mlir::BoolAttr>(raw_attr);
    if (!attr) {
      return absl::InvalidArgumentError(
          "Invalid field 'is_tma_allowed' in backend_config: "
          "expected a bool attribute");
    }
    is_tma_allowed = attr.getValue();
  }

  std::vector<int64_t> zeroed_outputs;
  if (mlir::Attribute raw_attr = attrs.get("zeroed_outputs")) {
    auto attr = mlir::dyn_cast<mlir::ArrayAttr>(raw_attr);
    if (!attr) {
      return absl::InvalidArgumentError(
          "Invalid field 'zeroed_outputs' in backend_config: "
          "expected an array attribute");
    }
    for (mlir::Attribute val : attr) {
      ABSL_ASSIGN_OR_RETURN(
          int64_t idx,
          ExtractInt64(val,
                       "Invalid field 'zeroed_outputs' in backend_config"));
      zeroed_outputs.push_back(idx);
    }
  }

  // The optional `serialized_metadata` attribute carries a JSON object emitted
  // from JAX's `pl.pallas_call(..., metadata=...)`. It is used to pass the
  // ROCm `waves_per_eu`. Any JSON parse failure leaves `waves_per_eu`
  // unset (0).
  int64_t waves_per_eu = 0;
  if (mlir::Attribute raw_attr = attrs.get("serialized_metadata")) {
    auto attr = mlir::dyn_cast<mlir::StringAttr>(raw_attr);
    if (!attr) {
      return absl::InvalidArgumentError(
          "Invalid field 'serialized_metadata' in backend_config: "
          "expected a string attribute");
    }
    llvm::Expected<llvm::json::Value> parsed =
        llvm::json::parse(attr.getValue());
    if (parsed) {
      if (llvm::json::Object* obj = parsed->getAsObject()) {
        if (std::optional<llvm::StringRef> v = obj->getString("waves_per_eu")) {
          int64_t tmp = 0;
          if (llvm::to_integer(*v, tmp) && tmp > 0) {
            waves_per_eu = tmp;
          }
        } else if (std::optional<int64_t> n = obj->getInteger("waves_per_eu")) {
          if (*n > 0) {
            waves_per_eu = *n;
          }
        }
      }
    } else {
      llvm::consumeError(parsed.takeError());
    }
  }
  return TritonCall{std::move(name), std::move(ir),
                    num_stages,      num_warps,
                    grid_x,          grid_y,
                    grid_z,          global_scratch_memory_size,
                    is_tma_allowed,  std::move(zeroed_outputs),
                    waves_per_eu};
}

}  // namespace xla::gpu
