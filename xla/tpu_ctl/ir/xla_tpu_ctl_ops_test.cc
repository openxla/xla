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

#include "xla/tpu_ctl/ir/xla_tpu_ctl_ops.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/tpu_ctl/ir/xla_tpu_ctl_attrs.h"
#include "xla/tpu_ctl/ir/xla_tpu_ctl_dialect.h"

namespace xla::tpu_ctl {
namespace {

class XlaTpuCtlOpsTest : public ::testing::Test {
 protected:
  XlaTpuCtlOpsTest() {
    context_.loadDialect<mlir::func::FuncDialect,
                         mlir::stablehlo::StablehloDialect, XlaTpuCtlDialect>();
  }

  mlir::OwningOpRef<mlir::ModuleOp> CreateModule() {
    return llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context_));
  }

  mlir::RankedTensorType MakeI32ScalarType() {
    return mlir::RankedTensorType::get({},
                                       mlir::IntegerType::get(&context_, 32));
  }

  mlir::Value MakeI32Const(mlir::OpBuilder& builder, int32_t value) {
    mlir::RankedTensorType scalar_ty = MakeI32ScalarType();
    return mlir::stablehlo::ConstantOp::create(
               builder, builder.getUnknownLoc(),
               mlir::DenseElementsAttr::get(scalar_ty, value))
        .getResult();
  }

  mlir::MLIRContext context_;
};

TEST_F(XlaTpuCtlOpsTest, ProgrammaticBuildVerifyAndRoundTrip) {
  mlir::OwningOpRef<mlir::ModuleOp> module = CreateModule();
  mlir::OpBuilder builder(&context_);
  mlir::Location loc = builder.getUnknownLoc();
  builder.setInsertionPointToEnd(module->getBody());

  mlir::Type bf16_ty = builder.getBF16Type();
  mlir::RankedTensorType q_ty = mlir::RankedTensorType::get({64, 128}, bf16_ty);
  mlir::RankedTensorType k_ty =
      mlir::RankedTensorType::get({128, 128}, bf16_ty);
  mlir::RankedTensorType tile_ty =
      mlir::RankedTensorType::get({16, 128}, bf16_ty);
  mlir::RankedTensorType i32_scalar_ty = MakeI32ScalarType();

  auto func_type =
      builder.getFunctionType({q_ty, k_ty, q_ty, i32_scalar_ty}, {q_ty});
  auto func =
      mlir::func::FuncOp::create(builder, loc, "tiled_kernel", func_type);
  mlir::Block* entry = func.addEntryBlock();
  builder.setInsertionPointToEnd(entry);

  mlir::Value q = entry->getArgument(0);
  mlir::Value k = entry->getArgument(1);
  mlir::Value init = entry->getArgument(2);
  mlir::Value dyn_grid = entry->getArgument(3);

  auto k_vmem = ColorOp::create(builder, loc, k, MemorySpace::kVmem,
                                ColorSite::kConsumer);

  auto pipeline = PipelineOp::create(
      builder, loc, /*results=*/mlir::TypeRange{q_ty},
      /*grid=*/mlir::ValueRange{dyn_grid}, /*inits=*/mlir::ValueRange{init},
      /*pipelined=*/builder.getBoolAttr(true),
      /*buffering_level=*/builder.getI64IntegerAttr(2),
      /*async_pipeliner=*/builder.getBoolAttr(true),
      /*pipeline_loop_carried_dus=*/builder.getBoolAttr(false),
      /*immediate_revisiting=*/nullptr,
      /*post_fusion_pipelined=*/builder.getBoolAttr(false),
      /*disable_loop_instr_hoisting=*/builder.getBoolAttr(true),
      /*allow_nested=*/builder.getBoolAttr(true),
      /*scoped_vmem_limit_kib=*/builder.getI64IntegerAttr(512));

  mlir::Block* body = builder.createBlock(&pipeline.getBody(), {},
                                          {i32_scalar_ty, q_ty}, {loc, loc});
  EXPECT_EQ(pipeline.getNumGridDims(), 1);
  EXPECT_EQ(pipeline.getCoordArgs().size(), 1);
  EXPECT_EQ(pipeline.getCarryArgs().size(), 1);

  builder.setInsertionPointToEnd(body);
  mlir::Value step_i = body->getArgument(0);
  mlir::Value carry_acc = body->getArgument(1);
  mlir::Value c16 = MakeI32Const(builder, 16);
  mlir::Value c0 = MakeI32Const(builder, 0);
  mlir::Value row = mlir::stablehlo::MulOp::create(builder, loc, step_i, c16);

  auto q_tile = BlockSliceOp::create(
      builder, loc, tile_ty, q, mlir::ValueRange{row, c0},
      builder.getDenseI64ArrayAttr({16, 128}), builder.getBoolAttr(false));

  mlir::ArrayAttr in_spaces = builder.getArrayAttr({
      builder.getUnitAttr(),
      MemorySpaceAttr::get(&context_, MemorySpace::kVmem),
  });
  auto fusion = FusionOp::create(
      builder, loc, /*results=*/mlir::TypeRange{tile_ty},
      /*inputs=*/mlir::ValueRange{q_tile.getResult(), k_vmem.getResult()},
      /*allow_split=*/builder.getBoolAttr(false),
      /*fusion_group=*/builder.getStringAttr("sdpa_qk"),
      /*scoped_vmem_limit_kib=*/builder.getI64IntegerAttr(256),
      /*buffering_level=*/builder.getI64IntegerAttr(2),
      /*fuse_limit=*/builder.getI64IntegerAttr(4),
      /*integer=*/nullptr,
      /*native_bf16=*/builder.getBoolAttr(true),
      /*in_memory_spaces=*/in_spaces);

  mlir::Block* fusion_body =
      builder.createBlock(&fusion.getBody(), {}, {tile_ty, k_ty}, {loc, loc});
  builder.setInsertionPointToEnd(fusion_body);
  auto exp_op =
      mlir::stablehlo::ExpOp::create(builder, loc, fusion_body->getArgument(0));
  auto windowed = WindowConfigOp::create(builder, loc, exp_op.getResult(),
                                         builder.getDenseI64ArrayAttr({1, 2}),
                                         builder.getDenseI64ArrayAttr({1, 4}));
  YieldOp::create(builder, loc, mlir::ValueRange{windowed.getResult()});

  builder.setInsertionPointToEnd(body);
  mlir::ArrayAttr tiles = builder.getArrayAttr({
      builder.getDenseI64ArrayAttr({8, 128}),
      builder.getDenseI64ArrayAttr({2, 1}),
  });
  auto layout_attr =
      LayoutAttr::get(&context_, builder.getDenseI64ArrayAttr({1, 0}), tiles);
  auto laid = LayoutOp::create(builder, loc, fusion.getResult(0), layout_attr);
  auto updated = BlockUpdateOp::create(
      builder, loc, q_ty, carry_acc, laid.getResult(),
      mlir::ValueRange{row, c0}, builder.getBoolAttr(true));
  YieldOp::create(builder, loc, mlir::ValueRange{updated.getResult()});

  builder.setInsertionPointToEnd(entry);
  mlir::func::ReturnOp::create(builder, loc, pipeline.getResults());

  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

  // Print and round trip through the parser.
  std::string printed;
  llvm::raw_string_ostream os(printed);
  module->print(os);

  mlir::OwningOpRef<mlir::ModuleOp> reparsed =
      mlir::parseSourceString<mlir::ModuleOp>(printed, &context_);
  ASSERT_TRUE(reparsed);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*reparsed)));
}

TEST_F(XlaTpuCtlOpsTest, ProgrammaticInvalidOpsRejectedByVerifier) {
  // Suppress expected diagnostic output during negative verification checks.
  mlir::ScopedDiagnosticHandler suppress_diags(
      &context_, [](mlir::Diagnostic&) { return mlir::success(); });

  mlir::Type f32_ty = mlir::Float32Type::get(&context_);
  mlir::RankedTensorType vec_ty =
      mlir::RankedTensorType::get({16, 128}, f32_ty);
  mlir::RankedTensorType i32_scalar_ty = MakeI32ScalarType();
  mlir::Location loc = mlir::UnknownLoc::get(&context_);

  // Case 1: LayoutAttr::getChecked rejects invalid permutation and non positive
  // tiles, and LayoutOp::verify rejects rank mismatch.
  {
    auto emit_error = [&]() { return mlir::emitError(loc); };
    mlir::OpBuilder builder(&context_);
    EXPECT_FALSE(LayoutAttr::getChecked(
        emit_error, &context_, builder.getDenseI64ArrayAttr({1, 1}), {}));
    EXPECT_FALSE(LayoutAttr::getChecked(
        emit_error, &context_, builder.getDenseI64ArrayAttr({1, 0}),
        builder.getArrayAttr({builder.getDenseI64ArrayAttr({0, 128})})));

    mlir::OwningOpRef<mlir::ModuleOp> module = CreateModule();
    builder.setInsertionPointToEnd(module->getBody());
    auto func =
        mlir::func::FuncOp::create(builder, loc, "bad_layout_rank",
                                   builder.getFunctionType({vec_ty}, {vec_ty}));
    mlir::Block* entry = func.addEntryBlock();
    builder.setInsertionPointToEnd(entry);
    auto rank3_attr =
        LayoutAttr::get(&context_, builder.getDenseI64ArrayAttr({2, 1, 0}), {});
    auto laid =
        LayoutOp::create(builder, loc, entry->getArgument(0), rank3_attr);
    mlir::func::ReturnOp::create(builder, loc, mlir::ValueRange{laid});
    EXPECT_TRUE(mlir::failed(mlir::verify(*module)));
  }

  // Case 2: Programmatically built FusionOp with contradicting ColorOp operand.
  {
    mlir::OwningOpRef<mlir::ModuleOp> module = CreateModule();
    mlir::OpBuilder builder(&context_);
    builder.setInsertionPointToEnd(module->getBody());
    auto func =
        mlir::func::FuncOp::create(builder, loc, "bad_fusion_color",
                                   builder.getFunctionType({vec_ty}, {vec_ty}));
    mlir::Block* entry = func.addEntryBlock();
    builder.setInsertionPointToEnd(entry);
    auto hbm_val = ColorOp::create(builder, loc, entry->getArgument(0),
                                   MemorySpace::kHbm, ColorSite::kProducer);
    mlir::ArrayAttr in_spaces = builder.getArrayAttr({
        MemorySpaceAttr::get(&context_, MemorySpace::kVmem),
    });
    auto fusion = FusionOp::create(builder, loc, mlir::TypeRange{vec_ty},
                                   mlir::ValueRange{hbm_val.getResult()},
                                   builder.getBoolAttr(false), nullptr, nullptr,
                                   nullptr, nullptr, nullptr,
                                   builder.getBoolAttr(false), in_spaces);
    mlir::Block* fbody =
        builder.createBlock(&fusion.getBody(), {}, {vec_ty}, {loc});
    builder.setInsertionPointToEnd(fbody);
    YieldOp::create(builder, loc, mlir::ValueRange{fbody->getArgument(0)});
    builder.setInsertionPointToEnd(entry);
    mlir::func::ReturnOp::create(builder, loc, fusion.getResults());
    EXPECT_TRUE(mlir::failed(mlir::verify(*module)));
  }

  // Case 3: Programmatically built PipelineOp with HBM color inside body.
  {
    mlir::OwningOpRef<mlir::ModuleOp> module = CreateModule();
    mlir::OpBuilder builder(&context_);
    builder.setInsertionPointToEnd(module->getBody());
    auto func = mlir::func::FuncOp::create(
        builder, loc, "bad_pipeline_hbm",
        builder.getFunctionType({i32_scalar_ty, vec_ty}, {vec_ty}));
    mlir::Block* entry = func.addEntryBlock();
    builder.setInsertionPointToEnd(entry);
    auto pipeline = PipelineOp::create(
        builder, loc, mlir::TypeRange{vec_ty},
        mlir::ValueRange{entry->getArgument(0)},
        mlir::ValueRange{entry->getArgument(1)}, builder.getBoolAttr(true),
        nullptr, builder.getBoolAttr(true), builder.getBoolAttr(false), nullptr,
        builder.getBoolAttr(false), builder.getBoolAttr(false),
        builder.getBoolAttr(false), nullptr);
    mlir::Block* pbody = builder.createBlock(
        &pipeline.getBody(), {}, {i32_scalar_ty, vec_ty}, {loc, loc});
    builder.setInsertionPointToEnd(pbody);
    auto added = mlir::stablehlo::AddOp::create(
        builder, loc, pbody->getArgument(1), pbody->getArgument(1));
    auto bad_color = ColorOp::create(builder, loc, added.getResult(),
                                     MemorySpace::kHbm, ColorSite::kProducer);
    YieldOp::create(builder, loc, mlir::ValueRange{bad_color.getResult()});
    builder.setInsertionPointToEnd(entry);
    mlir::func::ReturnOp::create(builder, loc, pipeline.getResults());
    EXPECT_TRUE(mlir::failed(mlir::verify(*module)));
  }

  // Case 4: Programmatically built BlockSliceOp directly inside func.func.
  {
    mlir::OwningOpRef<mlir::ModuleOp> module = CreateModule();
    mlir::OpBuilder builder(&context_);
    builder.setInsertionPointToEnd(module->getBody());
    auto func =
        mlir::func::FuncOp::create(builder, loc, "bad_slice_parent",
                                   builder.getFunctionType({vec_ty}, {vec_ty}));
    mlir::Block* entry = func.addEntryBlock();
    builder.setInsertionPointToEnd(entry);
    mlir::Value c0 = MakeI32Const(builder, 0);
    auto slice = BlockSliceOp::create(
        builder, loc, vec_ty, entry->getArgument(0), mlir::ValueRange{c0, c0},
        builder.getDenseI64ArrayAttr({16, 128}), builder.getBoolAttr(true));
    mlir::func::ReturnOp::create(builder, loc,
                                 mlir::ValueRange{slice.getResult()});
    EXPECT_TRUE(mlir::failed(mlir::verify(*module)));
  }

  // Case 5: Programmatically built WindowConfigOp on a block arg or with rank
  // mismatch.
  {
    mlir::OwningOpRef<mlir::ModuleOp> module = CreateModule();
    mlir::OpBuilder builder(&context_);
    builder.setInsertionPointToEnd(module->getBody());
    auto func =
        mlir::func::FuncOp::create(builder, loc, "bad_window_config_block_arg",
                                   builder.getFunctionType({vec_ty}, {vec_ty}));
    mlir::Block* entry = func.addEntryBlock();
    builder.setInsertionPointToEnd(entry);
    auto bad_wc = WindowConfigOp::create(builder, loc, entry->getArgument(0),
                                         builder.getDenseI64ArrayAttr({1, 2}),
                                         builder.getDenseI64ArrayAttr({1, 2}));
    mlir::func::ReturnOp::create(builder, loc,
                                 mlir::ValueRange{bad_wc.getResult()});
    EXPECT_TRUE(mlir::failed(mlir::verify(*module)));
  }
  {
    mlir::OwningOpRef<mlir::ModuleOp> module = CreateModule();
    mlir::OpBuilder builder(&context_);
    builder.setInsertionPointToEnd(module->getBody());
    auto func =
        mlir::func::FuncOp::create(builder, loc, "bad_window_config_rank",
                                   builder.getFunctionType({vec_ty}, {vec_ty}));
    mlir::Block* entry = func.addEntryBlock();
    builder.setInsertionPointToEnd(entry);
    auto added = mlir::stablehlo::AddOp::create(
        builder, loc, entry->getArgument(0), entry->getArgument(0));
    auto bad_wc =
        WindowConfigOp::create(builder, loc, added.getResult(),
                               builder.getDenseI64ArrayAttr({1, 2, 1}),
                               builder.getDenseI64ArrayAttr({1, 2, 2}));
    mlir::func::ReturnOp::create(builder, loc,
                                 mlir::ValueRange{bad_wc.getResult()});
    EXPECT_TRUE(mlir::failed(mlir::verify(*module)));
  }
  {
    mlir::OwningOpRef<mlir::ModuleOp> module = CreateModule();
    mlir::OpBuilder builder(&context_);
    builder.setInsertionPointToEnd(module->getBody());
    auto func =
        mlir::func::FuncOp::create(builder, loc, "bad_window_config_k_rank",
                                   builder.getFunctionType({vec_ty}, {vec_ty}));
    mlir::Block* entry = func.addEntryBlock();
    builder.setInsertionPointToEnd(entry);
    auto added = mlir::stablehlo::AddOp::create(
        builder, loc, entry->getArgument(0), entry->getArgument(0));
    auto bad_wc = WindowConfigOp::create(
        builder, loc, added.getResult(), builder.getDenseI64ArrayAttr({1, 2}),
        builder.getDenseI64ArrayAttr({1, 2, 2}));
    mlir::func::ReturnOp::create(builder, loc,
                                 mlir::ValueRange{bad_wc.getResult()});
    EXPECT_TRUE(mlir::failed(mlir::verify(*module)));
  }
}

}  // namespace
}  // namespace xla::tpu_ctl
