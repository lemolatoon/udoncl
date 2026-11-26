// Rewrites ONNX Split into one Slice per result.
//
// Split(input, split) along an axis cuts the axis into consecutive ranges of
// the given sizes (or equal parts without them). Result i is exactly
// Slice(input, starts = [offset_i], ends = [offset_i + size_i],
// axes = [axis], steps = [1]), so UdonCL lowers it with the Slice it already
// has, and the Device fuses each Slice into its readers.

#include "VRC/Conversion/Passes.h"

#include "ONNXRewriteSupport.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"

#include <numeric>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_DECOMPOSEONNXSPLITPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// The sizes Split cuts `extent` into, or nothing when they are not known.
std::optional<SmallVector<int64_t>> splitSizes(Operation *split,
                                               int64_t extent) {
  int64_t results = split->getNumResults();
  if (split->getNumOperands() >= 2 &&
      !onnx_rewrite::isNone(split->getOperand(1))) {
    auto sizes = onnx_rewrite::constantIntegers(split->getOperand(1));
    if (!sizes || static_cast<int64_t>(sizes->size()) != results)
      return std::nullopt;
    return sizes;
  }
  if (onnx_rewrite::integerAttribute(split, "num_outputs") ||
      extent % results != 0)
    return std::nullopt;
  return SmallVector<int64_t>(results, extent / results);
}

struct DecomposeONNXSplitPass
    : impl::DecomposeONNXSplitPassBase<DecomposeONNXSplitPass> {
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      llvm::DenseMap<Attribute, Value> constants;
      SmallVector<Operation *> splits;
      function.walk([&](Operation *operation) {
        if (operation->getName().getStringRef() == "onnx.Split")
          splits.push_back(operation);
      });
      for (Operation *split : splits) {
        auto input = dyn_cast<RankedTensorType>(split->getOperand(0).getType());
        if (!input)
          continue;
        int64_t rank = input.getRank();
        int64_t axis =
            onnx_rewrite::integerAttribute(split, "axis").value_or(0);
        if (axis < 0)
          axis += rank;
        if (axis < 0 || axis >= rank || input.isDynamicDim(axis))
          continue;
        auto sizes = splitSizes(split, input.getDimSize(axis));
        if (!sizes ||
            llvm::any_of(*sizes, [](int64_t size) { return size < 0; }) ||
            std::accumulate(sizes->begin(), sizes->end(), int64_t{0}) !=
                input.getDimSize(axis))
          continue;
        OpBuilder builder(split);
        onnx_rewrite::ONNXBuilder onnx(builder, split->getLoc(), constants);
        int64_t offset = 0;
        for (auto [result, size] : llvm::zip(split->getResults(), *sizes)) {
          SmallVector<int64_t> shape(input.getShape());
          shape[axis] = size;
          Value slice =
              onnx.slice(split->getOperand(0), axis, offset, offset + size,
                         RankedTensorType::get(shape, input.getElementType()));
          result.replaceAllUsesWith(slice);
          offset += size;
        }
        split->erase();
      }
    }
  }
};
} // namespace
} // namespace vrc
