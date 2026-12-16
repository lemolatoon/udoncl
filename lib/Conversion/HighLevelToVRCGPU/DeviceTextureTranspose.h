#ifndef VRC_DEVICE_TEXTURE_TRANSPOSE_H
#define VRC_DEVICE_TEXTURE_TRANSPOSE_H

#include "VRC/Conversion/DeviceTextureLayout.h"
#include "VRC/Dialect/VRCGPU/VRCGPUDialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace vrc::texturelayout {

struct TextureBinding {
  int32_t mutableId = 0;
  int32_t immutablePitch = 0;
};

using KernelBindings =
    llvm::DenseMap<int32_t,
                   mlir::SmallVector<mlir::SmallVector<TextureBinding>>>;

/// Recognize a full transposed read indexed by the output's linear word ID.
vrcgpu::TextureTransposeAttr matchTransposedRead(mlir::Value address,
                                                 llvm::ArrayRef<int32_t> grid);

void planPrivateTextureTransposes(mlir::ModuleOp host, mlir::ModuleOp device,
                                  const KernelBindings &bindings,
                                  llvm::ArrayRef<DeviceTextureSurface> surfaces,
                                  const llvm::DenseSet<int32_t> &fixed);

} // namespace vrc::texturelayout
#endif
