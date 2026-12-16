#ifndef VRC_CONVERSION_OPENCLDISPATCHSEQUENCE_H
#define VRC_CONVERSION_OPENCLDISPATCHSEQUENCE_H

#include <memory>

namespace mlir {
class Pass;
}

namespace vrc {

inline constexpr char kOpenCLDispatchScratchAttr[] =
    "vrc.opencl_dispatch_scratch";

/// Expand one logical OpenCL dispatch into one or more ordinary Device
/// dispatch calls. Their statuses remain internal to the public enqueue.
std::unique_ptr<mlir::Pass> createExpandOpenCLDispatchSequencesPass();

/// Stage a verified read/write buffer behind one ordinary OpenCL enqueue.
std::unique_ptr<mlir::Pass> createStageInPlaceOpenCLDispatchesPass();

} // namespace vrc

#endif
