#ifndef VRC_TRITON_TENSOR_VIEW_H
#define VRC_TRITON_TENSOR_VIEW_H

#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir {
class BlockArgument;
class DialectRegistry;
class Value;
namespace triton {
class FuncOp;
} // namespace triton
} // namespace mlir

namespace vrc {

bool isDenseTritonTilePointer(mlir::Value value, mlir::BlockArgument argument);
void registerTensorViewDialects(mlir::DialectRegistry &registry);
mlir::LogicalResult lowerTritonTensorView(mlir::triton::FuncOp source,
                                          llvm::ArrayRef<int64_t> bufferSizes,
                                          llvm::ArrayRef<int64_t> grid);

} // namespace vrc

#endif // VRC_TRITON_TENSOR_VIEW_H
