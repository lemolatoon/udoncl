#ifndef UDONCL_TOOLS_VRCCL_OPENCLUSERLAUNCHER_H
#define UDONCL_TOOLS_VRCCL_OPENCLUSERLAUNCHER_H

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

namespace udoncl {
struct NamedUserDeviceLibraries;

mlir::LogicalResult
emitOpenCLUserKernelLauncher(llvm::StringRef metadata, llvm::StringRef output,
                             const NamedUserDeviceLibraries &devices);
} // namespace udoncl

#endif
