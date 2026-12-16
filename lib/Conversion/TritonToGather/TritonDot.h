#pragma once

#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include <cstdint>

namespace mlir::triton {
class FuncOp;
}

namespace vrc {

mlir::LogicalResult lowerTritonDot(mlir::triton::FuncOp source,
                                   llvm::ArrayRef<int64_t> bufferSizes,
                                   llvm::ArrayRef<int64_t> grid);

} // namespace vrc
