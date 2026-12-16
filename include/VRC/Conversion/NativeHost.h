#ifndef VRC_CONVERSION_NATIVEHOST_H
#define VRC_CONVERSION_NATIVEHOST_H

#include <memory>

namespace mlir {
class Pass;
}

namespace vrc {
std::unique_ptr<mlir::Pass> createLowerHostToNativePass();
void registerNativeHostPasses();
} // namespace vrc

#endif
