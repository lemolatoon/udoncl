#ifndef VRC_ARTIFACT_DIALECT
#define VRC_ARTIFACT_DIALECT

include "mlir/IR/OpBase.td"

def Artifact_Dialect : Dialect {
  let name = "artifact";
  let useDefaultAttributePrinterParser = 1;
  let cppNamespace = "::vrc::artifact";
  let summary = "Linked and finalized UdonCL artifacts";
}

#endif
