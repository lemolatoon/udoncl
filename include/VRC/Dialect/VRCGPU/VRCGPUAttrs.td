#ifndef VRC_GPU_ATTRS
#define VRC_GPU_ATTRS
include "VRC/Dialect/VRCGPU/VRCGPUDialect.td"
include "mlir/IR/AttrTypeBase.td"

def VRCGPU_TextureTransposeAttr : AttrDef<VRCGPU_Dialect, "TextureTranspose"> {
  let mnemonic = "texture_transpose";
  let summary = "Transpose a logical row-major word matrix in one Device texture";
  let description = [{
    Logical word (row, column) is stored at physical ordinal
    column * rows + row. This permutes words before row-pitch or packed-texel
    addressing and leaves the allocation's capacity and encoding unchanged.
  }];
  let parameters = (ins "int32_t":$rows, "int32_t":$columns);
  let assemblyFormat = "`<` $rows `,` $columns `>`";
  let genVerifyDecl = 1;
}

#endif
