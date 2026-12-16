#ifndef VRC_CONVERSION_DEVICETEXTURELAYOUT_H
#define VRC_CONVERSION_DEVICETEXTURELAYOUT_H

#include "llvm/ADT/ArrayRef.h"
#include "mlir/Support/LogicalResult.h"
#include <cstdint>
#include <utility>

namespace mlir {
class ModuleOp;
}

namespace vrc {

/// Physical storage of one assigned mutable Device buffer. Width is measured
/// in 32-bit words, including the channels of a packed texture.
struct DeviceTextureSurface {
  int32_t id;
  int32_t width;
  int32_t height;
  int64_t capacityBytes;
  bool fixedGeometry = false;
};

/// Physical shader geometry before a gather kernel has an assigned layout.
std::pair<int32_t, int32_t>
defaultGatherTextureShape(int64_t words, llvm::ArrayRef<int32_t> grid,
                          llvm::ArrayRef<int32_t> textureShape,
                          int32_t rowPitch);

/// Plan Device texture addressing using statically assigned Host dispatches.
/// The surfaces are in the same order on return and retain their IDs and byte
/// capacities. The pass trims unused rows and compacts single-row pitches.
/// Raw dispatch capture uses the original logical word order.
mlir::LogicalResult
planDeviceTextureLayouts(mlir::ModuleOp host, mlir::ModuleOp device,
                         llvm::MutableArrayRef<DeviceTextureSurface> surfaces,
                         bool captureDeviceOutputs);

} // namespace vrc

#endif
