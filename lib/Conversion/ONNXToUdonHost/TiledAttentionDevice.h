#ifndef VRC_CONVERSION_ONNXTOUDONHOST_TILEDATTENTIONDEVICE_H
#define VRC_CONVERSION_ONNXTOUDONHOST_TILEDATTENTIONDEVICE_H

#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"
#include <string>

namespace vrc {

struct AttentionTileSurface {
  int32_t width = 0;
  int32_t height = 0;

  int64_t words() const { return int64_t{width} * height; }
};

/// Round up to whole packed texels. Any surface narrower than the ordinary
/// gather row pitch fits in a single row.
inline AttentionTileSurface attentionTileSurface(int64_t words) {
  if (words < 1 || words > vrcgpu::gatherMaxWords)
    return {};
  int64_t width = words >= vrcgpu::gatherSurfaceExtent
                      ? vrcgpu::gatherSurfaceExtent
                      : (words + 3) / 4 * 4;
  return {static_cast<int32_t>(width),
          static_cast<int32_t>((words + width - 1) / width)};
}

/// (source token, output token, base word) -> event. The logical window is
/// padded with zero and the base argument is bounded by maximumBaseWord.
mlir::FailureOr<std::string>
createAttentionTileWindowKernel(mlir::ModuleOp module, int64_t sourceWords,
                                int64_t outputWords, int64_t maximumBaseWord);

/// (left token, right token, output token) -> event. Join exactly the logical
/// words of the two inputs, and zero-pad the packed output surface.
mlir::FailureOr<std::string>
createAttentionTileConcatKernel(mlir::ModuleOp module, int64_t leftWords,
                                int64_t rightWords);

} // namespace vrc

#endif
