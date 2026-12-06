#ifndef VRC_ONNX_ATTENTION_TILE_PLAN_H
#define VRC_ONNX_ATTENTION_TILE_PLAN_H

#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>

namespace mlir {
class ModuleOp;
class OpBuilder;
class Value;
class ValueRange;
namespace func {
class FuncOp;
}
} // namespace mlir

namespace vrc {

struct ONNXHostGraph;

inline constexpr llvm::StringLiteral onnxAttentionTilePlanAttr =
    "udoncl.attention_tile_plan";

struct ONNXAttentionTilePlan {
  /// Original node indices in execution order, ending at the product of
  /// probabilities and values. The intermediate score has no storage.
  llvm::SmallVector<unsigned, 4> chain;
  unsigned query;
  unsigned key;
  unsigned value;
  int64_t heads;
  int64_t rows;
  int64_t keys;
  int64_t queryDepth;
  int64_t valueDepth;
  int64_t tileRows;
  int64_t deviceCost;
  int64_t fragmentWeight;
  llvm::SmallVector<unsigned> scratch;
  llvm::SmallVector<unsigned> pending;
  llvm::SmallVector<unsigned> carry;
  int64_t statisticsWords = 0;
  unsigned statistics = 0;

  int64_t tileCount() const { return heads * (rows / tileRows); }
};

mlir::FailureOr<llvm::SmallVector<ONNXAttentionTilePlan, 1>>
readONNXAttentionTilePlans(mlir::ModuleOp module, const ONNXHostGraph &graph);

/// Build one virtual Device graph per attention site to reuse the normal
/// numerical kernel emitters. Its tensor IDs map to the fixed scratch pool;
/// one optional scalar input instead refers to the original graph tensor.
ONNXHostGraph buildONNXAttentionTileGraph(const ONNXHostGraph &graph,
                                          const ONNXAttentionTilePlan &plan,
                                          unsigned &scale);

llvm::SmallVector<int64_t>
planONNXAttentionScratch(const ONNXHostGraph &graph,
                         llvm::MutableArrayRef<ONNXAttentionTilePlan> plans);

mlir::LogicalResult emitONNXAttentionTileLoop(
    mlir::ModuleOp module, mlir::func::FuncOp run, mlir::OpBuilder &builder,
    const ONNXHostGraph &graph, const ONNXAttentionTilePlan &plan,
    mlir::ValueRange scratch, llvm::function_ref<mlir::Value(unsigned)> buffer,
    llvm::function_ref<void(llvm::StringRef, mlir::ValueRange)> launch);

} // namespace vrc

#endif // VRC_ONNX_ATTENTION_TILE_PLAN_H
