#ifndef VRC_UDONHL_DIALECT
#define VRC_UDONHL_DIALECT
include "mlir/IR/OpBase.td"
def UdonHL_Dialect : Dialect {
  let name = "udonhl";
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
  let cppNamespace = "::vrc::udonhl";
  let summary = "Host memory and calls for Udon lowering";
}
#endif
