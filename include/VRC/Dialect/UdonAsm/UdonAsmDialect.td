#ifndef VRC_UDONASM_DIALECT
#define VRC_UDONASM_DIALECT
include "mlir/IR/OpBase.td"
def UdonAsm_Dialect : Dialect {
  let name = "udonasm";
  let cppNamespace = "::vrc::udonasm";
  let summary = "Low-level Udon VM instructions and program metadata";
}
#endif
