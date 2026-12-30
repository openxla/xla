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

#ifndef XLA_TPU_CTL_IR_XLA_TPU_CTL_OPS_TD
#define XLA_TPU_CTL_IR_XLA_TPU_CTL_OPS_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "xla/tpu_ctl/ir/xla_tpu_ctl_attrs.td"
include "xla/tpu_ctl/ir/xla_tpu_ctl_dialect.td"

class XlaTpuCtl_Op<string mnemonic, list<Trait> traits = []> :
      Op<XlaTpuCtlDialect, mnemonic, traits> {
}

def YieldOp : XlaTpuCtl_Op<"yield", [
    Pure, ReturnLike, Terminator,
    ParentOneOf<["PipelineOp", "FusionOp"]>]> {
  let summary = "Yields values from an xla_tpu_ctl.pipeline or xla_tpu_ctl.fusion region.";
  let description = [{
    Terminates the single block body of an `xla_tpu_ctl.pipeline` or
    `xla_tpu_ctl.fusion` region and forwards its operand values as the
    updated carries or fusion results.
  }];

  let arguments = (ins Variadic<AnyRankedTensor>:$values);
  let results = (outs);

  let builders = [
    OpBuilder<(ins), [{ /* empty yield */ }]>
  ];

  let assemblyFormat = "($values^ `:` type($values))? attr-dict";
  let hasVerifier = 1;
}

def PipelineOp : XlaTpuCtl_Op<"pipeline", [
    AttrSizedOperandSegments, RecursiveMemoryEffects, SingleBlock]> {
  let summary = "Structured N dimensional pipeline loop over a grid of tiles.";
  let description = [{
    Executes `body` over the Cartesian product of `grid` bounds (each a 0D
    `tensor<i32>`, supporting both static constants and runtime dynamic bounds)
    while threading `inits` as loop carried values.

    The body block takes `(*coords: tensor<i32>..., *carries: inits types...)`
    and terminates with `xla_tpu_ctl.yield` yielding values matching `inits`
    and the op's result types.

    When `buffering_level` is omitted, downstream lowering leaves the async
    pipelining level attribute unspecified so XLA uses its default unroll
    factor.
  }];

  let arguments = (ins
    Variadic<RankedTensorOf<[I32]>>:$grid,
    Variadic<AnyRankedTensor>:$inits,
    DefaultValuedAttr<BoolAttr, "true">:$pipelined,
    OptionalAttr<I64Attr>:$buffering_level,
    DefaultValuedAttr<BoolAttr, "true">:$async_pipeliner,
    DefaultValuedAttr<BoolAttr, "false">:$pipeline_loop_carried_dus,
    OptionalAttr<BoolAttr>:$immediate_revisiting,
    DefaultValuedAttr<BoolAttr, "false">:$post_fusion_pipelined,
    DefaultValuedAttr<BoolAttr, "false">:$disable_loop_instr_hoisting,
    DefaultValuedAttr<BoolAttr, "false">:$allow_nested,
    OptionalAttr<I64Attr>:$scoped_vmem_limit_kib
  );

  let results = (outs Variadic<AnyRankedTensor>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    `grid` `(` $grid `)` (`inits` `(` $inits^ `)`)?
    prop-dict attr-dict
    `:` `(` type($grid) `)` (`,` `(` type($inits)^ `)`)?
    (`->` `(` type($results)^ `)`)?
    $body
  }];

  let extraClassDeclaration = [{
    unsigned getNumGridDims() { return getGrid().size(); }

    mlir::Block::BlockArgListType getCoordArgs() {
      return getBody().getArguments().take_front(getNumGridDims());
    }

    mlir::Block::BlockArgListType getCarryArgs() {
      return getBody().getArguments().drop_front(getNumGridDims());
    }
  }];

  let hasVerifier = 1;
}

def BlockSliceOp : XlaTpuCtl_Op<"block_slice", [
    Pure, HasParent<"PipelineOp">]> {
  let summary = "Slices a static tile from a source tensor inside a pipeline body.";
  let description = [{
    Reads a tile of static shape `slice_sizes` from `src` starting at 0D
    integer scalar coordinates `start_indices`. Must sit directly inside an
    `xla_tpu_ctl.pipeline` body block.

    When `revisits_tile` is false, the programmer promises that tiles read by
    distinct pipeline steps are not revisited in a way that requires caching.
  }];

  let arguments = (ins
    AnyRankedTensor:$src,
    Variadic<AnyRankedTensor>:$start_indices,
    DenseI64ArrayAttr:$slice_sizes,
    DefaultValuedAttr<BoolAttr, "true">:$revisits_tile
  );

  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $src `[` $start_indices `]` `sizes` `=` $slice_sizes
    prop-dict attr-dict
    `:` `(` type($src) (`,` type($start_indices)^)? `)` `->` type($result)
  }];

  let hasVerifier = 1;
}

def BlockUpdateOp : XlaTpuCtl_Op<"block_update", [
    Pure, HasParent<"PipelineOp">]> {
  let summary = "Updates a tile inside a destination tensor inside a pipeline body.";
  let description = [{
    Writes `update` into `dst` starting at 0D integer scalar coordinates
    `start_indices` and returns the updated tensor. Must sit directly inside
    an `xla_tpu_ctl.pipeline` body block.

    When `disjoint` is true, the region written by one pipeline step is not
    read or written by any other step.
  }];

  let arguments = (ins
    AnyRankedTensor:$dst,
    AnyRankedTensor:$update,
    Variadic<AnyRankedTensor>:$start_indices,
    DefaultValuedAttr<BoolAttr, "true">:$disjoint
  );

  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $dst `,` $update `[` $start_indices `]`
    prop-dict attr-dict
    `:` `(` type($dst) `,` type($update) (`,` type($start_indices)^)? `)` `->` type($result)
  }];

  let hasVerifier = 1;
}

def FusionOp : XlaTpuCtl_Op<"fusion", [
    RecursiveMemoryEffects, SingleBlock]> {
  let summary = "Structured XLA:TPU fusion region with typed fusion controls.";
  let description = [{
    Groups the operations in `body` into a controlled XLA fusion boundary.
    Explicit operands `inputs` map one to one onto the body block arguments;
    outer SSA values such as constants may also be captured directly.

    `allow_split` defaults to false (emitting `MUST_FUSE`); setting it to true
    allows XLA to split the body (emitting `MAXIMAL_FUSE`). Explicit
    `fusion_group` names must be unique across non splittable
    (`allow_split = false`) fusions within a module; splittable
    (`allow_split = true`) fusions may share a `fusion_group`.

    `in_memory_spaces`, when present, has one entry per explicit operand in
    `inputs`, where each entry is either an `#xla_tpu_ctl.memory_space<...>`
    attribute or `unit` for unconstrained operands.
  }];

  let arguments = (ins
    Variadic<AnyRankedTensor>:$inputs,
    DefaultValuedAttr<BoolAttr, "false">:$allow_split,
    OptionalAttr<StrAttr>:$fusion_group,
    OptionalAttr<I64Attr>:$scoped_vmem_limit_kib,
    OptionalAttr<I64Attr>:$buffering_level,
    OptionalAttr<I64Attr>:$fuse_limit,
    OptionalAttr<I64Attr>:$integer,
    DefaultValuedAttr<BoolAttr, "false">:$native_bf16,
    OptionalAttr<ArrayAttr>:$in_memory_spaces
  );

  let results = (outs Variadic<AnyRankedTensor>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    `(` $inputs `)`
    prop-dict attr-dict
    `:` `(` type($inputs) `)` `->` `(` type($results) `)`
    $body
  }];

  let hasVerifier = 1;
}

def ColorOp : XlaTpuCtl_Op<"color", [
    Pure, SameOperandsAndResultType]> {
  let summary = "Point memory space placement constraint on a tensor value.";
  let description = [{
    Value semantics are identity. Constrains the buffer holding `input` to
    reside in `memory_space` either where it is produced (`site = producer`)
    or where consumers of the result read it (`site = consumer`).
  }];

  let arguments = (ins
    AnyRankedTensor:$input,
    XlaTpuCtl_MemorySpaceAttr:$memory_space,
    XlaTpuCtl_ColorSiteAttr:$site
  );

  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` type($result)
  }];

  let hasVerifier = 1;
}

def LayoutOp : XlaTpuCtl_Op<"layout", [
    Pure, SameOperandsAndResultType]> {
  let summary = "Physical memory layout and tiling constraint on a tensor value.";
  let description = [{
    Value semantics are identity. Constrains the physical layout (`minor_to_major`
    and optional `tiles`) of `input`, lowering to XLA `@LayoutConstraint`.
  }];

  let arguments = (ins
    AnyRankedTensor:$input,
    XlaTpuCtl_LayoutAttr:$layout
  );

  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` type($result)
  }];

  let hasVerifier = 1;
}

def WindowConfigOp : XlaTpuCtl_Op<"window_config", [
    Pure, SameOperandsAndResultType]> {
  let summary = "Window bounds configuration attached to a defining tensor op.";
  let description = [{
    Value semantics are identity. Attaches `output_window_bounds` and
    `kernel_window_bounds` to the operation defining `input` during export to
    StableHLO. Both arrays must be non empty with strictly positive entries and
    lengths matching the rank of `input`, and `input` must be defined by an
    operation rather than a block argument.
  }];

  let arguments = (ins
    AnyRankedTensor:$input,
    DenseI64ArrayAttr:$output_window_bounds,
    DenseI64ArrayAttr:$kernel_window_bounds
  );

  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` type($result)
  }];

  let hasVerifier = 1;
}

#endif  // XLA_TPU_CTL_IR_XLA_TPU_CTL_OPS_TD
