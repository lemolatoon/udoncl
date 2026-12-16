#ifndef VRC_CONVERSION_RMSNORMDEVICEVARIANT_H
#define VRC_CONVERSION_RMSNORMDEVICEVARIANT_H

#include "llvm/ADT/StringRef.h"

namespace vrc {
inline constexpr llvm::StringLiteral rmsNormDeviceVariantAttr =
    "udoncl.onnx_rms_norm_device_variant";
void registerImportRmsNormDeviceVariantPass();
} // namespace vrc

#endif
