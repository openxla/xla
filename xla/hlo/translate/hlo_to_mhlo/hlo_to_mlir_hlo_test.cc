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

#include "xla/hlo/translate/hlo_to_mhlo/hlo_to_mlir_hlo.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/array.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/ir/stack_frames.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/translate/hlo_to_mhlo/hlo_function_importer.h"
#include "xla/hlo/translate/hlo_to_mhlo/location_importer.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/mlir_hlo/utils/unregistered_attributes.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

int CountTupleOps(mlir::func::FuncOp func) {
  int count = 0;
  func.walk([&](mlir::stablehlo::TupleOp) { ++count; });
  return count;
}

int CountGetTupleElementOps(mlir::func::FuncOp func) {
  int count = 0;
  func.walk([&](mlir::stablehlo::GetTupleElementOp) { ++count; });
  return count;
}

TEST(HloToMlirHloTest,
     ErasesDeadAndEmptyTupleChainsAfterUnfoldableGetTupleElement) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule dead_tuples_after_unfoldable_gte

    ENTRY main {
      p0 = f32[4] parameter(0)
      p1 = (f32[4], f32[4]) parameter(1)
      empty_dead = () tuple()
      inner = (f32[4], ()) tuple(p0, empty_dead)
      outer = ((f32[4], ()), f32[4]) tuple(inner, p0)
      gte_inner = (f32[4], ()) get-tuple-element(outer), index=0
      gte_x = f32[4] get-tuple-element(gte_inner), index=0
      gte_param = f32[4] get-tuple-element(p1), index=1
      cc = (f32[4], f32[4]) custom-call(gte_x), custom_call_target="opaque"
      gte_cc = f32[4] get-tuple-element(cc), index=0
      sum0 = f32[4] add(gte_x, gte_param)
      ROOT sum1 = f32[4] add(sum0, gte_cc)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));

  mlir::MLIRContext ctx;
  // Unflattened: both gte_param and gte_cc are unfoldable; all 3 dead tuples
  // must still be erased, while the 2 unfoldable GTEs remain.
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> mlir_unflat,
      ConvertHloToMlirHlo(ctx, module.get(), /*import_all_computations=*/false,
                          /*flatten_computation_args_result=*/false,
                          /*emit_stablehlo=*/true));
  auto main_unflat = mlir_unflat->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(main_unflat);
  EXPECT_EQ(CountTupleOps(main_unflat), 0);
  EXPECT_EQ(CountGetTupleElementOps(main_unflat), 2);

  // Flattened: the synthetic param tuple is also folded and erased despite the
  // trailing unfoldable gte_cc.
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> mlir_flat,
      ConvertHloToMlirHlo(ctx, module.get(), /*import_all_computations=*/false,
                          /*flatten_computation_args_result=*/true,
                          /*emit_stablehlo=*/true));
  auto main_flat = mlir_flat->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(main_flat);
  EXPECT_EQ(CountTupleOps(main_flat), 0);
  EXPECT_EQ(CountGetTupleElementOps(main_flat), 1);
}

TEST(HloToMlirHloTest, PreservesLiveEmptyTupleReturn) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule live_empty_tuple

    ENTRY main {
      p0 = f32[4] parameter(0)
      dead_empty = () tuple()
      dead_pair = (f32[4], ()) tuple(p0, dead_empty)
      folded = f32[4] get-tuple-element(dead_pair), index=0
      cc = (f32[4], f32[4]) custom-call(folded), custom_call_target="opaque"
      unused_unfoldable = f32[4] get-tuple-element(cc), index=1
      ROOT live_empty = () tuple()
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> mlir_mod,
      ConvertHloToMlirHlo(ctx, module.get(), /*import_all_computations=*/false,
                          /*flatten_computation_args_result=*/false,
                          /*emit_stablehlo=*/true));
  auto main_fn = mlir_mod->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(main_fn);
  EXPECT_EQ(CountTupleOps(main_fn), 1);
}

TEST(HloToMlirHloTest,
     PreservesExactShardingSyntaxAcrossCollisionPairsAndCaches) {
  using DS = NamedSharding::DimensionSharding;

  Mesh m22({2, 2}, {"x", "y"});
  Mesh m22_renamed({2, 2}, {"a", "b"});
  ASSERT_OK_AND_ASSIGN(
      Mesh m22_transposed_iota,
      Mesh::TryCreate(TileAssignment({2, 2}, {2, 2}, {1, 0}), {"x", "y"}));
  Array<int64_t> arr_22({2, 2});
  arr_22.SetValues({0, 2, 1, 3});
  Mesh m22_explicit_array(arr_22, {"x", "y"});
  Mesh m_empty;
  Mesh m_sd0(0);
  Mesh m_sd1(1);
  Mesh m_1({1}, {"x"});
  Mesh m_12({1, 2}, {"a", "b"});
  Mesh m_4({4}, {"x"});
  const std::string nul_ab("a\0b", 3);
  const std::string nul_bc("\0bc", 3);
  Mesh m_nul1({2, 2}, {nul_ab, "c"});
  Mesh m_nul2({2, 2}, {"a", nul_bc});

  OpMetadata sharding_md;
  sharding_md.set_op_name("user_md");

  std::vector<HloSharding> cases;
  // 1. Closed {} vs open {?}.
  cases.emplace_back(NamedSharding(m22, {DS({}, /*is_closed=*/true)}));
  cases.emplace_back(NamedSharding(m22, {DS({}, /*is_closed=*/false)}));
  // 2. Axis rename with identical device assignment.
  cases.emplace_back(
      NamedSharding(m22, {DS({AxisRef(0)}, /*is_closed=*/true)}));
  cases.emplace_back(
      NamedSharding(m22_renamed, {DS({AxisRef(0)}, /*is_closed=*/true)}));
  // 3. Implicit vs explicit replicated_axes.
  cases.emplace_back(NamedSharding(m22, {DS({AxisRef(0)}, /*is_closed=*/true)},
                                   /*replicated_axes=*/{AxisRef(1)}));
  // 4. Transposed iota vs explicit non-iota device_ids (V3 and V2).
  cases.emplace_back(
      NamedSharding(m22_transposed_iota, {DS({AxisRef(0)}, true)}));
  cases.emplace_back(
      NamedSharding(m22_explicit_array, {DS({AxisRef(0)}, true)}));
  cases.push_back(HloSharding::IotaTile({4}, {2, 2}, {1, 0}));
  Array<int64_t> arr_4({4});
  arr_4.SetValues({0, 2, 1, 3});
  cases.push_back(HloSharding::Tile(arr_4));
  // 5 & 7 & 16 & 17. V3 empty/size-1/single-device vs V2 replicated.
  cases.emplace_back(NamedSharding(m_empty));
  cases.push_back(HloSharding::Replicate());
  cases.emplace_back(NamedSharding(m_1));
  cases.emplace_back(NamedSharding(m_1, {}, /*replicated_axes=*/{AxisRef(0)}));
  cases.emplace_back(NamedSharding(m_1, {DS({}, /*is_closed=*/true)}));
  cases.emplace_back(NamedSharding(m_sd0));
  cases.emplace_back(NamedSharding(m_sd1));
  // 6 & 11. V2 reduction_op on Unreduced() and Replicate().
  cases.push_back(HloSharding::Unreduced());
  HloSharding v2_unred_max = HloSharding::Unreduced();
  v2_unred_max.set_reduction_op(ReductionOp::kMax);
  cases.push_back(v2_unred_max);
  HloSharding v2_unred_min = HloSharding::Unreduced();
  v2_unred_min.set_reduction_op(ReductionOp::kMin);
  cases.push_back(v2_unred_min);
  HloSharding v2_rep_max = HloSharding::Replicate();
  v2_rep_max.set_reduction_op(ReductionOp::kMax);
  cases.push_back(v2_rep_max);
  // 8. Partial size-1 unreduced_axes {'b'} vs {'a', 'b'} and reduction_op.
  cases.emplace_back(
      NamedSharding(m_12, {}, {}, /*unreduced_axes=*/{AxisRef(1)}));
  cases.emplace_back(
      NamedSharding(m_12, {}, {}, /*unreduced_axes=*/{AxisRef(0), AxisRef(1)}));
  cases.emplace_back(NamedSharding(m_12, {}, {},
                                   /*unreduced_axes=*/{AxisRef(1)}, {}, {},
                                   ReductionOp::kMax));
  cases.emplace_back(NamedSharding(m_12, {}, {},
                                   /*unreduced_axes=*/{AxisRef(1)}, {}, {},
                                   ReductionOp::kMin));
  cases.emplace_back(
      NamedSharding(m_12, {}, {}, {}, /*manual_axes=*/{AxisRef(1)}));
  // 9. ShardAs(-1) vs ShardLike(-1) vs ShardAs(7) vs ShardLike(7) vs none.
  HloSharding sa_neg1 = HloSharding::Replicate();
  sa_neg1.SetShardGroup(HloSharding::ShardAs(-1));
  cases.push_back(sa_neg1);
  HloSharding sl_neg1 = HloSharding::Replicate();
  sl_neg1.SetShardGroup(HloSharding::ShardLike(-1));
  cases.push_back(sl_neg1);
  HloSharding sa_7 = HloSharding::Replicate();
  sa_7.SetShardGroup(HloSharding::ShardAs(7));
  cases.push_back(sa_7);
  HloSharding sl_7 = HloSharding::Replicate();
  sl_7.SetShardGroup(HloSharding::ShardLike(7));
  cases.push_back(sl_7);
  // 10. SingleDevice(-1), SingleDevice(-2), SingleDevice(0), SingleDevice(3),
  // plus Manual and Unknown.
  cases.push_back(HloSharding::SingleDevice(-1));
  cases.push_back(HloSharding::SingleDevice(-2));
  cases.push_back(HloSharding::SingleDevice(0));
  cases.push_back(HloSharding::SingleDevice(3));
  cases.push_back(HloSharding::Manual());
  cases.push_back(HloSharding::Unknown());
  // 12 & 13. V2 Subgroup vs PartialTile and subgroup ordering.
  cases.push_back(
      HloSharding::Subgroup(TileAssignment({2, 2}), {OpSharding::REPLICATED}));
  cases.push_back(HloSharding::PartialTile(TileAssignment({2, 2})));
  HloSharding sub_mu = HloSharding::Subgroup(
      TileAssignment({2, 2, 2}), {OpSharding::MANUAL, OpSharding::UNREDUCED});
  sub_mu.set_reduction_op(ReductionOp::kMin);
  cases.push_back(sub_mu);
  HloSharding sub_um = HloSharding::Subgroup(
      TileAssignment({2, 2, 2}), {OpSharding::UNREDUCED, OpSharding::MANUAL});
  sub_um.set_reduction_op(ReductionOp::kMin);
  cases.push_back(sub_um);
  // 14. Embedded NUL prefix-split axis names.
  cases.emplace_back(
      NamedSharding(m_nul1, {DS({AxisRef(0), AxisRef(1)}, true)}));
  cases.emplace_back(
      NamedSharding(m_nul2, {DS({AxisRef(0), AxisRef(1)}, true)}));
  // 15. Full AxisRef vs sub-axes.
  cases.emplace_back(NamedSharding(m_4, {DS({AxisRef(0)}, true)}));
  cases.emplace_back(NamedSharding(m_4, {DS({AxisRef(0, {1, 2})}, true)}));
  cases.emplace_back(NamedSharding(m_4, {DS({AxisRef(0, {2, 2})}, true)}));
  // 18. Metadata bypass (V2 + V3) and >1024 non-iota array bypass.
  cases.push_back(HloSharding::Replicate({sharding_md}));
  cases.push_back(HloSharding::Replicate({}));
  cases.emplace_back(
      NamedSharding(m22, {DS({AxisRef(0)}, true)}, {}, {}, {}, {sharding_md}));
  Array<int64_t> large_arr({1025});
  std::vector<int64_t> perm(1025);
  std::iota(perm.begin(), perm.end(), 0);
  std::swap(perm[0], perm[1024]);
  large_arr.SetValues(perm);
  cases.push_back(HloSharding::Tile(large_arr));
  Array<int64_t> large_arr2({1025});
  std::swap(perm[1], perm[1023]);
  large_arr2.SetValues(perm);
  cases.push_back(HloSharding::Tile(large_arr2));

  // Large iota sharding: must NOT materialize its lazy array during import.
  auto shared_large_iota =
      std::make_shared<const HloSharding>(HloSharding::IotaTile({2048}));
  auto shared_with_md =
      std::make_shared<const HloSharding>(HloSharding::Manual({sharding_md}));

  const Shape s = ShapeUtil::MakeShape(F32, {4096});
  HloModule module("sharding_cache_test", HloModuleConfig());
  HloComputation::Builder b("main");
  HloInstruction* x =
      b.AddInstruction(HloInstruction::CreateParameter(0, s, "p0"));
  x->set_sharding(shared_large_iota);

  std::vector<std::string> expected;
  // Two passes over every case to exercise both misses and L2 hits.
  for (int pass = 0; pass < 2; ++pass) {
    for (const HloSharding& sh : cases) {
      x = b.AddInstruction(
          HloInstruction::CreateUnary(s, HloOpcode::kNegate, x));
      x->set_sharding(sh);
      expected.push_back(sh.ToString(/*include_metadata=*/true));
    }
  }
  // Shared sharding_ptr L1 hits (use_count > 2), including metadata-bearing.
  for (int k = 0; k < 3; ++k) {
    x = b.AddInstruction(HloInstruction::CreateUnary(s, HloOpcode::kNegate, x));
    x->set_sharding(shared_large_iota);
    expected.push_back(shared_large_iota->ToString(/*include_metadata=*/true));
    x = b.AddInstruction(HloInstruction::CreateUnary(s, HloOpcode::kNegate, x));
    x->set_sharding(shared_with_md);
    expected.push_back(shared_with_md->ToString(/*include_metadata=*/true));
  }
  module.AddEntryComputation(b.Build());

  // Check lazy iota array is untouched before and after import.
  EXPECT_EQ(shared_large_iota->tile_assignment().array_ptr(), nullptr);
  const HloInstruction* unshared_iota = nullptr;
  for (const HloInstruction* inst :
       module.entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kNegate && inst->has_sharding() &&
        !inst->sharding().UseNamedShardingLeaf() &&
        inst->sharding().IsTiledLeaf() &&
        inst->sharding().tile_assignment().iota().has_value()) {
      unshared_iota = inst;
      break;
    }
  }
  ASSERT_NE(unshared_iota, nullptr);
  EXPECT_EQ(unshared_iota->sharding().tile_assignment().array_ptr(), nullptr);

  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> mlir_mod,
      ConvertHloToMlirHlo(ctx, &module, /*import_all_computations=*/false,
                          /*flatten_computation_args_result=*/true,
                          /*emit_stablehlo=*/true));
  EXPECT_EQ(shared_large_iota->tile_assignment().array_ptr(), nullptr);
  EXPECT_EQ(unshared_iota->sharding().tile_assignment().array_ptr(), nullptr);

  auto main_fn = mlir_mod->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(main_fn);
  auto arg_sh = main_fn.getArgAttrOfType<mlir::StringAttr>(0, kMhloSharding);
  ASSERT_TRUE(arg_sh);
  EXPECT_EQ(arg_sh.getValue(),
            shared_large_iota->ToString(/*include_metadata=*/true));
  auto res_sh = main_fn.getResultAttrOfType<mlir::StringAttr>(0, kMhloSharding);
  ASSERT_TRUE(res_sh);
  EXPECT_EQ(res_sh.getValue(), expected.back());

  std::vector<std::string> actual;
  main_fn.walk([&](mlir::stablehlo::NegOp neg) {
    auto attr = neg->getAttrOfType<mlir::StringAttr>(kMhloSharding);
    ASSERT_TRUE(attr);
    actual.push_back(attr.getValue().str());
  });
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(actual[i], expected[i]) << "mismatch at index " << i;
  }

  // Also verify token root and unflattened tuple parameter/result shardings.
  HloModule tok_mod("token_and_tuple_sharding", HloModuleConfig());
  HloComputation::Builder tb("main");
  const Shape tup_shape =
      ShapeUtil::MakeTupleShape({s, ShapeUtil::MakeTokenShape()});
  HloInstruction* tp =
      tb.AddInstruction(HloInstruction::CreateParameter(0, tup_shape, "tp"));
  HloSharding tup_sh =
      HloSharding::Tuple(tup_shape, {cases[0], HloSharding::SingleDevice(0)});
  tp->set_sharding(tup_sh);
  HloInstruction* tok = tb.AddInstruction(HloInstruction::CreateGetTupleElement(
      ShapeUtil::MakeTokenShape(), tp, 1));
  tok->set_sharding(HloSharding::Manual());
  tok_mod.AddEntryComputation(tb.Build());
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> tok_mlir,
      ConvertHloToMlirHlo(ctx, &tok_mod, /*import_all_computations=*/false,
                          /*flatten_computation_args_result=*/false,
                          /*emit_stablehlo=*/true));
  auto tok_fn = tok_mlir->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(tok_fn);
  EXPECT_EQ(
      tok_fn.getArgAttrOfType<mlir::StringAttr>(0, kMhloSharding).getValue(),
      tup_sh.ToString(/*include_metadata=*/true));
  EXPECT_EQ(
      tok_fn.getResultAttrOfType<mlir::StringAttr>(0, kMhloSharding).getValue(),
      HloSharding::Manual().ToString(/*include_metadata=*/true));
}

TEST(HloToMlirHloTest,
     PreservesExactInstructionLocationsAcrossMetadataAndStackFrames) {
  HloModule module("location_memo_test", HloModuleConfig());
  StackFrameIndexProto frames;
  frames.add_file_names("model.py");
  frames.add_file_names("layer.py");
  frames.add_file_names("");
  frames.add_function_names("train_step");
  frames.add_function_names("forward");
  frames.add_function_names("");
  auto* fl0 = frames.add_file_locations();
  fl0->set_file_name_id(1);
  fl0->set_function_name_id(1);
  fl0->set_line(10);
  fl0->set_column(2);
  auto* fl1 = frames.add_file_locations();
  fl1->set_file_name_id(2);
  fl1->set_function_name_id(2);
  fl1->set_line(42);
  fl1->set_column(4);
  fl1->set_end_line(44);
  fl1->set_end_column(8);
  auto* fl2 = frames.add_file_locations();
  fl2->set_file_name_id(3);
  fl2->set_function_name_id(3);
  // Frame 1: root frame.
  auto* sf1 = frames.add_stack_frames();
  sf1->set_file_location_id(1);
  sf1->set_parent_frame_id(0);
  // Frame 2: child of frame 1.
  auto* sf2 = frames.add_stack_frames();
  sf2->set_file_location_id(2);
  sf2->set_parent_frame_id(1);
  // Frame 3: in-bounds empty location -> resolves to UnknownLoc.
  auto* sf3 = frames.add_stack_frames();
  sf3->set_file_location_id(3);
  sf3->set_parent_frame_id(0);
  ASSERT_OK_AND_ASSIGN(StackFrames stack_frames,
                       StackFrames::FromProto(std::move(frames)));
  module.set_stack_frames(std::move(stack_frames));

  const Shape f32_4 = ShapeUtil::MakeShape(F32, {4});
  const Shape pair_shape = ShapeUtil::MakeTupleShape({f32_4, f32_4});

  std::vector<OpMetadata> mds;
  // Empty op_name with metadata present.
  OpMetadata md_empty_name;
  md_empty_name.set_op_type("jit");
  mds.push_back(md_empty_name);
  // op_name only and op_name + op_type (including colons and embedded NULs).
  OpMetadata md_name;
  md_name.set_op_name("jit(fn)/add");
  mds.push_back(md_name);
  OpMetadata md_name_colon;
  md_name_colon.set_op_name("add:");
  mds.push_back(md_name_colon);
  OpMetadata md_typed;
  md_typed.set_op_name("jit(fn)/add");
  md_typed.set_op_type("add");
  mds.push_back(md_typed);
  OpMetadata md_nul;
  md_nul.set_op_name(std::string("op\0a", 4));
  md_nul.set_op_type(std::string("ty\0b", 4));
  mds.push_back(md_nul);
  // Valid stack_frame_id 1 and 2 (with and without source_file, repeated).
  for (int id : {1, 2, 2, 1}) {
    OpMetadata md;
    md.set_op_name("jit(fn)/mul");
    md.set_op_type("mul");
    md.set_stack_frame_id(id);
    if (id == 2) {
      md.set_source_file("ignored_when_frame_valid.py");
      md.set_source_line(99);
    }
    mds.push_back(md);
  }
  // Empty/invalid/negative/OOB stack_frame_id with and without source_file.
  for (int id : {3, -1, 99}) {
    OpMetadata md_no_src;
    md_no_src.set_op_name("bad_frame");
    md_no_src.set_stack_frame_id(id);
    mds.push_back(md_no_src);
    OpMetadata md_with_src = md_no_src;
    md_with_src.set_op_type("neg");
    md_with_src.set_source_file("fallback.py");
    md_with_src.set_source_line(7);
    md_with_src.set_source_column(3);
    mds.push_back(md_with_src);
  }
  // stack_frame_id == 0 with single-point and range source_file.
  OpMetadata md_src_pt;
  md_src_pt.set_op_name("src_pt");
  md_src_pt.set_source_file("pt.py");
  md_src_pt.set_source_line(12);
  md_src_pt.set_source_column(5);
  mds.push_back(md_src_pt);
  OpMetadata md_src_range;
  md_src_range.set_op_name("src_range");
  md_src_range.set_op_type("neg");
  md_src_range.set_source_file("range.py");
  md_src_range.set_source_line(12);
  md_src_range.set_source_column(5);
  md_src_range.set_source_end_line(15);
  md_src_range.set_source_end_column(9);
  mds.push_back(md_src_range);

  // Callee shares importer caches across computations.
  HloComputation::Builder cb("callee");
  HloInstruction* cp =
      cb.AddInstruction(HloInstruction::CreateParameter(0, f32_4, "cp"));
  HloInstruction* cneg = cb.AddInstruction(
      HloInstruction::CreateUnary(f32_4, HloOpcode::kNegate, cp));
  cneg->set_metadata(mds[6]);
  HloComputation* callee = module.AddEmbeddedComputation(cb.Build());

  HloComputation::Builder b("main");
  HloInstruction* p_tuple =
      b.AddInstruction(HloInstruction::CreateParameter(0, pair_shape, "ptup"));
  p_tuple->set_metadata(mds[6]);
  HloInstruction* x = b.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32_4, p_tuple, 0));
  std::vector<const HloInstruction*> negs;
  // Metadata-free op (!has_metadata()).
  x = b.AddInstruction(
      HloInstruction::CreateUnary(f32_4, HloOpcode::kNegate, x));
  negs.push_back(x);
  for (int pass = 0; pass < 2; ++pass) {
    for (const OpMetadata& md : mds) {
      x = b.AddInstruction(
          HloInstruction::CreateUnary(f32_4, HloOpcode::kNegate, x));
      x->set_metadata(md);
      negs.push_back(x);
    }
  }
  b.AddInstruction(HloInstruction::CreateCall(f32_4, {x}, callee));
  module.AddEntryComputation(b.Build());

  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> mlir_mod,
      ConvertHloToMlirHlo(ctx, &module, /*import_all_computations=*/false,
                          /*flatten_computation_args_result=*/true,
                          /*emit_stablehlo=*/true));

  llvm::SmallVector<mlir::LocationAttr> ref_frames;
  auto main_fn = mlir_mod->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(main_fn);
  const mlir::Location expected_param_loc =
      mlir::hlo::GenerateInstructionLocation(p_tuple, &ctx, &ref_frames);
  ASSERT_EQ(main_fn.getNumArguments(), 2u);
  EXPECT_EQ(main_fn.getArgument(0).getLoc(), expected_param_loc);
  EXPECT_EQ(main_fn.getArgument(1).getLoc(), expected_param_loc);

  std::vector<mlir::Location> got_locs;
  main_fn.walk(
      [&](mlir::stablehlo::NegOp op) { got_locs.push_back(op.getLoc()); });
  ASSERT_EQ(got_locs.size(), negs.size());
  for (size_t i = 0; i < negs.size(); ++i) {
    EXPECT_EQ(got_locs[i], mlir::hlo::GenerateInstructionLocation(negs[i], &ctx,
                                                                  &ref_frames))
        << "location mismatch at index " << i;
  }

  auto callee_fn = mlir_mod->lookupSymbol<mlir::func::FuncOp>("callee");
  ASSERT_TRUE(callee_fn);
  callee_fn.walk([&](mlir::stablehlo::NegOp op) {
    EXPECT_EQ(op.getLoc(),
              mlir::hlo::GenerateInstructionLocation(cneg, &ctx, &ref_frames));
  });
}

TEST(HloToMlirHloTest,
     ImportsDynamicAndStaticShapesAndNestedRegionsWithCustomCalls) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule nested_regions_and_custom_calls

    cond {
      s = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(s), index=0
      lim = s32[] constant(3)
      ROOT lt = pred[] compare(i, lim), direction=LT
    }

    branch0 {
      x = f32[4] parameter(0)
      ROOT r = f32[4] negate(x), frontend_attributes={tag="b0"}
    }

    branch1 {
      x = f32[4] parameter(0)
      ROOT r = f32[4] abs(x)
    }

    body {
      s = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(s), index=0
      v = f32[4] get-tuple-element(s), index=1
      one = s32[] constant(1)
      ni = s32[] add(i, one)
      nv = f32[4] conditional(i, v, v), branch_computations={branch0, branch1}
      ROOT ns = (s32[], f32[4]) tuple(ni, nv)
    }

    ENTRY main {
      p0 = f32[4] parameter(0), frontend_attributes={arg_tag="in"}
      p1 = s32[] parameter(1)
      dyn = f32[<=4] set-dimension-size(p0, p1), dimensions={0}
      dyn_abs = f32[<=4] abs(dyn)
      cc_shlo = f32[4] custom-call(p0), custom_call_target="shlo_op",
          custom_call_has_side_effect=true,
          api_version=API_VERSION_STATUS_RETURNING
      cc_mhlo = f32[4] custom-call(cc_shlo), custom_call_target="mhlo_op",
          schedule=SCHEDULE_LATEST
      z = s32[] constant(0)
      init = (s32[], f32[4]) tuple(z, cc_mhlo)
      loop = (s32[], f32[4]) while(init), condition=cond, body=body
      lv = f32[4] get-tuple-element(loop), index=1
      ROOT out = (f32[4], f32[<=4]) tuple(lv, dyn_abs)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));

  mlir::MLIRContext ctx;
  for (bool flatten : {false, true}) {
    ASSERT_OK_AND_ASSIGN(
        mlir::OwningOpRef<mlir::ModuleOp> mlir_mod,
        ConvertHloToMlirHlo(ctx, module.get(),
                            /*import_all_computations=*/false,
                            /*flatten_computation_args_result=*/flatten,
                            /*emit_stablehlo=*/false));
    auto main_fn = mlir_mod->lookupSymbol<mlir::func::FuncOp>("main");
    ASSERT_TRUE(main_fn);
    auto arg_fe = main_fn.getArgAttrOfType<mlir::DictionaryAttr>(
        0, kMhloFrontendAttributes);
    ASSERT_TRUE(arg_fe);
    EXPECT_EQ(llvm::cast<mlir::StringAttr>(arg_fe.get("arg_tag")).getValue(),
              "in");

    int mhlo_cc = 0;
    main_fn.walk([&](mlir::mhlo::CustomCallOp cc) {
      ++mhlo_cc;
      if (cc.getCallTargetName() == "shlo_op") {
        EXPECT_TRUE(cc.getHasSideEffect());
        EXPECT_EQ(
            cc.getApiVersion(),
            mlir::mhlo::CustomCallApiVersion::API_VERSION_STATUS_RETURNING);
      } else {
        EXPECT_EQ(cc.getCallTargetName(), "mhlo_op");
        EXPECT_FALSE(cc.getHasSideEffect());
      }
    });
    EXPECT_EQ(mhlo_cc, 2);
  }

  // Directly verify the StableHLO custom_call path (no schedule attribute).
  const HloInstruction* cc_shlo =
      module->entry_computation()->GetInstructionWithName("cc_shlo");
  ASSERT_NE(cc_shlo, nullptr);
  mlir::OwningOpRef<mlir::ModuleOp> cc_scratch =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&ctx));
  mlir::SymbolTable cc_symtab(cc_scratch.get());
  mlir::OpBuilder cc_builder(&ctx);
  cc_builder.setInsertionPointToStart(cc_scratch->getBody());
  auto cc_fn = mlir::func::FuncOp::create(
      cc_builder, cc_builder.getUnknownLoc(), "cc_fn",
      cc_builder.getFunctionType(
          {mlir::RankedTensorType::get({4}, cc_builder.getF32Type())}, {}));
  mlir::Block* cc_blk = cc_fn.addEntryBlock();
  cc_builder.setInsertionPointToStart(cc_blk);
  llvm::SmallVector<mlir::Value> cc_ops{cc_blk->getArgument(0)};
  ASSERT_OK_AND_ASSIGN(mlir::Operation * shlo_op,
                       HloFunctionImporter::ImportInstruction(
                           cc_shlo, cc_ops, cc_symtab, &cc_builder,
                           /*flatten_computation_args_result=*/false,
                           DynamicShapeHandlingMode::kDynamic));
  auto shlo_cc = llvm::dyn_cast<mlir::stablehlo::CustomCallOp>(shlo_op);
  ASSERT_TRUE(shlo_cc);
  EXPECT_EQ(shlo_cc.getCallTargetName(), "shlo_op");
  EXPECT_TRUE(shlo_cc.getHasSideEffect());
  EXPECT_EQ(
      shlo_cc.getApiVersion(),
      mlir::stablehlo::CustomCallApiVersion::API_VERSION_STATUS_RETURNING);

  // Directly exercise DynamicShapeHandlingMode::kDynamic vs kConvertToStatic.
  const HloInstruction* dyn_abs =
      module->entry_computation()->GetInstructionWithName("dyn_abs");
  ASSERT_NE(dyn_abs, nullptr);
  mlir::OwningOpRef<mlir::ModuleOp> scratch =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&ctx));
  mlir::SymbolTable symtab(scratch.get());
  mlir::OpBuilder builder(&ctx);
  auto fn_ty = builder.getFunctionType(
      {mlir::RankedTensorType::get({mlir::ShapedType::kDynamic},
                                   builder.getF32Type())},
      {});
  builder.setInsertionPointToStart(scratch->getBody());
  auto fn =
      mlir::func::FuncOp::create(builder, builder.getUnknownLoc(), "f", fn_ty);
  mlir::Block* blk = fn.addEntryBlock();
  builder.setInsertionPointToStart(blk);
  llvm::SmallVector<mlir::Value> ops{blk->getArgument(0)};

  ASSERT_OK_AND_ASSIGN(mlir::Operation * dyn_op,
                       HloFunctionImporter::ImportInstruction(
                           dyn_abs, ops, symtab, &builder,
                           /*flatten_computation_args_result=*/false,
                           DynamicShapeHandlingMode::kDynamic));
  auto dyn_ty =
      llvm::cast<mlir::RankedTensorType>(dyn_op->getResult(0).getType());
  EXPECT_TRUE(dyn_ty.isDynamicDim(0));

  ASSERT_OK_AND_ASSIGN(mlir::Operation * static_op,
                       HloFunctionImporter::ImportInstruction(
                           dyn_abs, ops, symtab, &builder,
                           /*flatten_computation_args_result=*/false,
                           DynamicShapeHandlingMode::kConvertToStatic));
  auto static_ty =
      llvm::cast<mlir::RankedTensorType>(static_op->getResult(0).getType());
  EXPECT_FALSE(static_ty.isDynamicDim(0));
  EXPECT_EQ(static_ty.getDimSize(0), 4);
}

}  // namespace
}  // namespace xla
