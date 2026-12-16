#ifndef VRC_LINALG_GATHER_H
#define VRC_LINALG_GATHER_H

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace vrc {

// Lower a pure, fully covered tensor permutation and pointwise computation.
mlir::LogicalResult lowerLinalgGather(mlir::func::FuncOp source,
                                      llvm::StringRef entryName,
                                      bool tritonLaunch);
void registerLinalgGatherPass();

} // namespace vrc

#endif // VRC_LINALG_GATHER_H
