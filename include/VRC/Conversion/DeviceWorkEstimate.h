#ifndef VRC_CONVERSION_DEVICEWORKESTIMATE_H
#define VRC_CONVERSION_DEVICEWORKESTIMATE_H

#include "mlir/Support/LogicalResult.h"
#include <cstdint>

namespace vrc {
namespace vrc {
class DispatchOp;
}

/// Estimate raster work plus texel loads using the dispatch's static geometry
/// and fragment cost declaration. Returns failure for invalid declarations.
mlir::FailureOr<int64_t>
estimateDeviceDispatchWork(::vrc::vrc::DispatchOp dispatch,
                           int64_t fragmentWeight);
} // namespace vrc

#endif // VRC_CONVERSION_DEVICEWORKESTIMATE_H
