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

#ifndef XLA_TPU_CTL_IR_XLA_TPU_CTL_ATTRS_TD
#define XLA_TPU_CTL_IR_XLA_TPU_CTL_ATTRS_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "xla/tpu_ctl/ir/xla_tpu_ctl_dialect.td"

class XlaTpuCtl_Attr<string name, list<Trait> traits = []> :
      AttrDef<XlaTpuCtlDialect, name, traits> {
}

def XlaTpuCtl_MemorySpace : I32EnumAttr<
    "MemorySpace",
    "TPU buffer memory space for placement constraints.",
    [
      I32EnumAttrCase<"kHbm", 0, "hbm">,
      I32EnumAttrCase<"kVmem", 1, "vmem">,
      I32EnumAttrCase<"kSmem", 2, "smem">,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::xla::tpu_ctl";
}

def XlaTpuCtl_MemorySpaceAttr :
    EnumAttr<XlaTpuCtlDialect, XlaTpuCtl_MemorySpace, "memory_space"> {
  let assemblyFormat = "`<` $value `>`";
}

def XlaTpuCtl_ColorSite : I32EnumAttr<
    "ColorSite",
    "Site where a point memory space constraint applies.",
    [
      I32EnumAttrCase<"kProducer", 0, "producer">,
      I32EnumAttrCase<"kConsumer", 1, "consumer">,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::xla::tpu_ctl";
}

def XlaTpuCtl_ColorSiteAttr :
    EnumAttr<XlaTpuCtlDialect, XlaTpuCtl_ColorSite, "color_site"> {
  let assemblyFormat = "`<` $value `>`";
}

def XlaTpuCtl_LayoutAttr : XlaTpuCtl_Attr<"Layout"> {
  let mnemonic = "layout";
  let summary = "Physical memory layout and optional tiling descriptor.";
  let description = [{
    Encodes a physical dimension permutation (`minor_to_major`) and optional
    hierarchical tile dimensions (`tiles`, an array of `DenseI64ArrayAttr`
    entries matching the XLA `@LayoutConstraint` tiling format, such as
    `[array<i64: 8, 128>, array<i64: 2, 1>]`).
  }];
  let parameters = (ins
    "::mlir::DenseI64ArrayAttr":$minor_to_major,
    OptionalParameter<"::mlir::ArrayAttr", "{}">:$tiles
  );
  let assemblyFormat =
      "`<` `minor_to_major` `=` $minor_to_major (`,` `tiles` `=` $tiles^)? `>`";
  let genVerifyDecl = 1;
}

#endif  // XLA_TPU_CTL_IR_XLA_TPU_CTL_ATTRS_TD
