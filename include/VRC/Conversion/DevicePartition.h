#ifndef VRC_CONVERSION_DEVICEPARTITION_H
#define VRC_CONVERSION_DEVICEPARTITION_H

#include "mlir/Support/LogicalResult.h"
#include <cstdint>

namespace mlir {
class ModuleOp;
}

namespace vrc {
struct DevicePartitionBudget {
  int64_t deviceCost = 0;
  int64_t fragmentWeight = 16;
};

/// Run the two Device partition passes over a pair of detached modules.
/// Host and Device remain owned by the caller. The passes may update both.
mlir::LogicalResult runDevicePartitionPasses(mlir::ModuleOp host,
                                             mlir::ModuleOp device,
                                             DevicePartitionBudget budget);
} // namespace vrc

#endif
