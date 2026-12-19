/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <variant>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"
#include "xla/mlir/tools/mlir_interpreter/framework/registration.h"
#include "xla/mlir/tools/mlir_interpreter/framework/tensor_or_memref.h"

namespace mlir {
namespace interpreter {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;

SmallVector<InterpreterValue> ReturnOp(MutableArrayRef<InterpreterValue> args,
                                       mlir::Operation*, InterpreterState&) {
  return {args.begin(), args.end()};
}

class BeforeOpSpy : public InterpreterListener {
 public:
  void BeforeOp(ArrayRef<InterpreterValue>, mlir::Operation*) override {
    called_ = true;
  }
  bool called() const { return called_; }

 private:
  bool called_ = false;
};

InterpreterValue MakeTupleValue(ArrayRef<InterpreterValue> elements) {
  Tuple tuple;
  tuple.values.reserve(elements.size());
  for (const InterpreterValue& elem : elements) {
    tuple.values.push_back(std::make_shared<InterpreterValue>(elem));
  }
  return InterpreterValue{std::move(tuple)};
}

class IndexBitWidthTest : public ::testing::Test {
 protected:
  IndexBitWidthTest() : context_(MLIRContext::Threading::DISABLED) {
    context_.loadDialect<func::FuncDialect>();
  }

  static InterpreterOptions MakeOptions(IndexBitWidth width,
                                        const OpRegistry& registry,
                                        int* error_count = nullptr) {
    InterpreterOptions options;
    options.index_bitwidth = width;
    options.error_handler = [error_count](llvm::StringRef) {
      if (error_count != nullptr) {
        ++(*error_count);
      }
    };
    options.op_lookup = [&registry](llvm::StringRef name) {
      return registry.GetFunction(name);
    };
    return options;
  }

  static OpRegistry MakeReturnRegistry() {
    OpRegistry registry;
    registry.Register("func.return", ReturnOp);
    return registry;
  }

  static OpRegistry MakeCallRegistry(SmallVector<InterpreterValue> results) {
    OpRegistry registry = MakeReturnRegistry();
    registry.Register("func.call",
                      [results = std::move(results)](
                          MutableArrayRef<InterpreterValue>, mlir::Operation*,
                          InterpreterState&) -> SmallVector<InterpreterValue> {
                        return results;
                      });
    return registry;
  }

  absl::StatusOr<SmallVector<InterpreterValue>> Run(
      llvm::StringRef mlir_source, ArrayRef<InterpreterValue> args,
      InterpreterOptions options) {
    OwningOpRef<ModuleOp> module =
        parseSourceString<ModuleOp>(mlir_source, &context_);
    if (!module) {
      return absl::InternalError("failed to parse test MLIR");
    }
    auto entry = module->lookupSymbol<func::FuncOp>("main");
    if (!entry) {
      return absl::InternalError("missing @main");
    }
    SymbolTable symbols(*module);
    return RunInterpreter(symbols, entry, args, std::move(options));
  }

  MLIRContext context_;
};

TEST_F(IndexBitWidthTest, StateHelpersRespectIndexBitWidth) {
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>("", &context_);
  ASSERT_TRUE(module);
  SymbolTable symbols(*module);
  IndexType index_ty = IndexType::get(&context_);

  InterpreterOptions opts32;
  opts32.index_bitwidth = IndexBitWidth::k32;
  const InterpreterState state32(symbols, std::move(opts32));
  EXPECT_EQ(state32.GetOptions().index_bitwidth, IndexBitWidth::k32);
  EXPECT_EQ(state32.MakeIndex((int64_t{1} << 32) + 7),
            InterpreterValue{int32_t{7}});
  EXPECT_TRUE(state32.DispatchScalarType(index_ty, [](auto dummy) {
    return std::is_same_v<decltype(dummy), int32_t>;
  }));
  EXPECT_TRUE(std::holds_alternative<TensorOrMemref<int32_t>>(
      state32.MakeTensor(index_ty, {3}).storage));

  const InterpreterState state64(symbols, InterpreterOptions{});
  EXPECT_EQ(state64.GetOptions().index_bitwidth, IndexBitWidth::k64);
  EXPECT_EQ(state64.MakeIndex((int64_t{1} << 32) + 7),
            InterpreterValue{(int64_t{1} << 32) + 7});
  EXPECT_TRUE(state64.DispatchScalarType(index_ty, [](auto dummy) {
    return std::is_same_v<decltype(dummy), int64_t>;
  }));
  EXPECT_TRUE(std::holds_alternative<TensorOrMemref<int64_t>>(
      state64.MakeTensor(index_ty, {3}).storage));
}

TEST_F(IndexBitWidthTest, BlockArgMismatchSkipsOpsAndReportsWidthAndOrigin) {
  constexpr llvm::StringRef kIndexIdMlir = R"mlir(
    func.func @main(%arg0: index) -> index {
      func.return %arg0 : index
    }
  )mlir";
  OpRegistry registry = MakeReturnRegistry();

  BeforeOpSpy spy;
  InterpreterOptions opts32 = MakeOptions(IndexBitWidth::k32, registry);
  opts32.listener = &spy;
  EXPECT_THAT(
      Run(kIndexIdMlir, {InterpreterValue{int64_t{5}}}, std::move(opts32)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("32-bit scalar"))));
  EXPECT_FALSE(spy.called());

  EXPECT_THAT(
      Run(kIndexIdMlir, {InterpreterValue{int32_t{5}}},
          MakeOptions(IndexBitWidth::k64, registry)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("64-bit scalar"))));
}

TEST_F(IndexBitWidthTest, ScalarOpResultMismatchReportsOpNameAndWidth) {
  constexpr llvm::StringRef kProduceIndexMlir = R"mlir(
    func.func private @produce() -> index
    func.func @main() -> index {
      %0 = func.call @produce() : () -> index
      func.return %0 : index
    }
  )mlir";

  OpRegistry bad_k32 = MakeCallRegistry({InterpreterValue{int64_t{9}}});
  EXPECT_THAT(
      Run(kProduceIndexMlir, {}, MakeOptions(IndexBitWidth::k32, bad_k32)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"))));

  OpRegistry bad_k64 = MakeCallRegistry({InterpreterValue{int32_t{9}}});
  EXPECT_THAT(
      Run(kProduceIndexMlir, {}, MakeOptions(IndexBitWidth::k64, bad_k64)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("64-bit scalar"))));
}

TEST_F(IndexBitWidthTest, ShapedIndexEnforcesWidthUnderK32AndK64) {
  constexpr llvm::StringRef kProduceTensorIndexMlir = R"mlir(
    func.func private @produce() -> tensor<2xindex>
    func.func @main() -> tensor<2xindex> {
      %0 = func.call @produce() : () -> tensor<2xindex>
      func.return %0 : tensor<2xindex>
    }
  )mlir";

  const InterpreterValue tensor64{TensorOrMemref<int64_t>::Empty({2})};
  const InterpreterValue tensor32{TensorOrMemref<int32_t>::Empty({2})};

  OpRegistry reg64 = MakeCallRegistry({tensor64});
  OpRegistry reg32 = MakeCallRegistry({tensor32});

  EXPECT_THAT(
      Run(kProduceTensorIndexMlir, {}, MakeOptions(IndexBitWidth::k32, reg64)),
      StatusIs(
          absl::StatusCode::kInternal,
          AllOf(HasSubstr("func.call"), HasSubstr("32-bit tensor/memref"))));
  EXPECT_THAT(
      Run(kProduceTensorIndexMlir, {}, MakeOptions(IndexBitWidth::k32, reg32)),
      IsOkAndHolds(ElementsAre(Eq(tensor32))));

  EXPECT_THAT(
      Run(kProduceTensorIndexMlir, {}, MakeOptions(IndexBitWidth::k64, reg32)),
      StatusIs(
          absl::StatusCode::kInternal,
          AllOf(HasSubstr("func.call"), HasSubstr("64-bit tensor/memref"))));
  EXPECT_THAT(
      Run(kProduceTensorIndexMlir, {}, MakeOptions(IndexBitWidth::k64, reg64)),
      IsOkAndHolds(ElementsAre(Eq(tensor64))));
}

TEST_F(IndexBitWidthTest, NestedShapedIndexEnforcesStorageWidth) {
  constexpr llvm::StringRef kNestedMemrefMlir = R"mlir(
    func.func @main(%m: memref<2xvector<4xindex>>) -> memref<2xvector<4xindex>> {
      func.return %m : memref<2xvector<4xindex>>
    }
  )mlir";
  OpRegistry registry = MakeReturnRegistry();
  const InterpreterValue memref32{TensorOrMemref<int32_t>::Empty({2, 4})};
  const InterpreterValue memref64{TensorOrMemref<int64_t>::Empty({2, 4})};

  EXPECT_THAT(Run(kNestedMemrefMlir, {memref64},
                  MakeOptions(IndexBitWidth::k32, registry)),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("block argument"),
                             HasSubstr("32-bit tensor/memref"))));
  EXPECT_THAT(Run(kNestedMemrefMlir, {memref32},
                  MakeOptions(IndexBitWidth::k32, registry)),
              IsOkAndHolds(ElementsAre(Eq(memref32))));

  EXPECT_THAT(Run(kNestedMemrefMlir, {memref32},
                  MakeOptions(IndexBitWidth::k64, registry)),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("block argument"),
                             HasSubstr("64-bit tensor/memref"))));
  EXPECT_THAT(Run(kNestedMemrefMlir, {memref64},
                  MakeOptions(IndexBitWidth::k64, registry)),
              IsOkAndHolds(ElementsAre(Eq(memref64))));
}

TEST_F(IndexBitWidthTest, TupleContainingIndexEnforcesStorageWidth) {
  constexpr llvm::StringRef kTupleMlir = R"mlir(
    func.func private @produce() -> tuple<i32, index, tensor<2xindex>>
    func.func @main() -> tuple<i32, index, tensor<2xindex>> {
      %0 = func.call @produce() : () -> tuple<i32, index, tensor<2xindex>>
      func.return %0 : tuple<i32, index, tensor<2xindex>>
    }
  )mlir";

  const InterpreterValue tensor32{TensorOrMemref<int32_t>::Empty({2})};
  const InterpreterValue tensor64{TensorOrMemref<int64_t>::Empty({2})};

  const InterpreterValue valid_k32 = MakeTupleValue(
      {InterpreterValue{int32_t{1}}, InterpreterValue{int32_t{2}}, tensor32});
  const InterpreterValue bad_scalar_k32 = MakeTupleValue(
      {InterpreterValue{int32_t{1}}, InterpreterValue{int64_t{2}}, tensor32});
  const InterpreterValue bad_shaped_k32 = MakeTupleValue(
      {InterpreterValue{int32_t{1}}, InterpreterValue{int32_t{2}}, tensor64});
  const InterpreterValue valid_k64 = MakeTupleValue(
      {InterpreterValue{int32_t{1}}, InterpreterValue{int64_t{2}}, tensor64});

  OpRegistry reg_valid_k32 = MakeCallRegistry({valid_k32});
  EXPECT_THAT(
      Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k32, reg_valid_k32)),
      IsOkAndHolds(ElementsAre(Eq(valid_k32))));

  OpRegistry reg_bad_scalar = MakeCallRegistry({bad_scalar_k32});
  EXPECT_THAT(
      Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k32, reg_bad_scalar)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"))));

  OpRegistry reg_bad_shaped = MakeCallRegistry({bad_shaped_k32});
  EXPECT_THAT(
      Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k32, reg_bad_shaped)),
      StatusIs(
          absl::StatusCode::kInternal,
          AllOf(HasSubstr("func.call"), HasSubstr("32-bit tensor/memref"))));

  OpRegistry reg_valid_k64 = MakeCallRegistry({valid_k64});
  EXPECT_THAT(
      Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k64, reg_valid_k64)),
      IsOkAndHolds(ElementsAre(Eq(valid_k64))));
  EXPECT_THAT(
      Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k64, reg_valid_k32)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("64-bit scalar"))));
}

TEST_F(IndexBitWidthTest, ExemptsOpaqueHandleAndUnusedEmptyTupleOnly) {
  constexpr llvm::StringRef kExemptMlir = R"mlir(
    func.func @main(%m: memref<2xindex>, %unused: index) -> memref<2xindex> {
      func.return %m : memref<2xindex>
    }
  )mlir";
  constexpr llvm::StringRef kUsedIndexMlir = R"mlir(
    func.func @main(%used: index) -> index {
      func.return %used : index
    }
  )mlir";
  OpRegistry registry = MakeReturnRegistry();

  EXPECT_THAT(
      Run(kExemptMlir, {InterpreterValue{OpaqueHandle{1}}, InterpreterValue{}},
          MakeOptions(IndexBitWidth::k32, registry)),
      IsOkAndHolds(ElementsAre(Eq(InterpreterValue{OpaqueHandle{1}}))));

  // An empty Tuple placeholder is rejected when the index value has uses.
  EXPECT_THAT(
      Run(kUsedIndexMlir, {InterpreterValue{}},
          MakeOptions(IndexBitWidth::k32, registry)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("32-bit scalar"))));
}

TEST_F(IndexBitWidthTest, StopsOnFirstMismatchAndInvokesErrorHandlerOnce) {
  constexpr llvm::StringRef kTwoArgsMlir = R"mlir(
    func.func @main(%a: index, %b: index) -> (index, index) {
      func.return %a, %b : index, index
    }
  )mlir";
  constexpr llvm::StringRef kTwoResultsMlir = R"mlir(
    func.func private @produce() -> (index, index)
    func.func @main() -> (index, index) {
      %0, %1 = func.call @produce() : () -> (index, index)
      func.return %0, %1 : index, index
    }
  )mlir";

  int block_arg_errors = 0;
  OpRegistry ret_registry = MakeReturnRegistry();
  EXPECT_THAT(
      Run(kTwoArgsMlir,
          {InterpreterValue{int64_t{1}}, InterpreterValue{int64_t{2}}},
          MakeOptions(IndexBitWidth::k32, ret_registry, &block_arg_errors)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("32-bit scalar"))));
  EXPECT_EQ(block_arg_errors, 1);

  int op_result_errors = 0;
  OpRegistry call_registry = MakeCallRegistry(
      {InterpreterValue{int64_t{1}}, InterpreterValue{int64_t{2}}});
  EXPECT_THAT(
      Run(kTwoResultsMlir, {},
          MakeOptions(IndexBitWidth::k32, call_registry, &op_result_errors)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"))));
  EXPECT_EQ(op_result_errors, 1);
}

}  // namespace
}  // namespace interpreter
}  // namespace mlir
