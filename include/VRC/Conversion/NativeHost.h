#ifndef VRC_CONVERSION_NATIVEHOST_H
#define VRC_CONVERSION_NATIVEHOST_H

#include "mlir/Support/LogicalResult.h"
#include <memory>
#include <string>

namespace mlir {
class ModuleOp;
class Pass;
} // namespace mlir

namespace vrc {
std::unique_ptr<mlir::Pass> createLowerHostToNativePass();
std::unique_ptr<mlir::Pass> createLowerHostDeviceToNativePass();
void registerNativeHostPasses();
enum class NativeHostMode { Sync, Async, Scheduled };
mlir::FailureOr<std::string> emitNativeHostBitcode(mlir::ModuleOp linkedHost,
                                                   NativeHostMode mode);
} // namespace vrc

#endif
