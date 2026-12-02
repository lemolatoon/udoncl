#include "VRC/Conversion/Passes.h"

#include "ONNXRewriteSupport.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_DECOMPOSEONNXCONVBIASPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// Conv(X, W, B) -> Add(Conv(X, W), B as [M, 1, ..., 1]).
struct SplitConvBias : RewritePattern {
  explicit SplitConvBias(MLIRContext *context)
      : RewritePattern("onnx.Conv", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *conv,
                                PatternRewriter &rewriter) const override {
    if (conv->getNumOperands() != 3 || conv->getNumResults() != 1 ||
        onnx_rewrite::isNone(conv->getOperand(2)))
      return rewriter.notifyMatchFailure(conv, "no bias");
    Value bias = conv->getOperand(2);
    auto result = dyn_cast<RankedTensorType>(conv->getResult(0).getType());
    auto biasType = dyn_cast<RankedTensorType>(bias.getType());
    if (!result || result.getRank() < 3 || !biasType ||
        biasType.getRank() != 1 || result.isDynamicDim(1) ||
        biasType.getDimSize(0) != result.getDimSize(1))
      return rewriter.notifyMatchFailure(conv, "bias is not one per channel");
    SmallVector<int64_t> shape(result.getRank() - 1, 1);
    shape[0] = result.getDimSize(1);
    auto shapedBias = RankedTensorType::get(shape, biasType.getElementType());
    llvm::DenseMap<Attribute, Value> constants;
    onnx_rewrite::ONNXBuilder onnx(rewriter, conv->getLoc(), constants);
    rewriter.setInsertionPointAfter(conv);
    Value broadcastBias;
    if (DenseElementsAttr values = onnx_rewrite::denseConstant(bias))
      broadcastBias = onnx.constant(values.reshape(shapedBias));
    else
      broadcastBias = onnx.reshape(bias, shape, shapedBias);
    OperationState none(conv->getLoc(), "onnx.NoValue");
    none.addTypes(rewriter.getNoneType());
    none.addAttribute("value", rewriter.getUnitAttr());
    rewriter.setInsertionPoint(conv);
    Value noBias = rewriter.create(none)->getResult(0);
    rewriter.modifyOpInPlace(conv, [&] { conv->setOperand(2, noBias); });
    // The Add follows the Conv, and the Reshape of a run-time bias.
    rewriter.setInsertionPointAfter(
        broadcastBias.getDefiningOp()->isBeforeInBlock(conv)
            ? conv
            : broadcastBias.getDefiningOp());
    Value sum =
        onnx.create("onnx.Add", {conv->getResult(0), broadcastBias}, result);
    rewriter.replaceAllUsesExcept(conv->getResult(0), sum, sum.getDefiningOp());
    return success();
  }
};

struct DecomposeONNXConvBiasPass
    : impl::DecomposeONNXConvBiasPassBase<DecomposeONNXConvBiasPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<SplitConvBias>(&getContext());
    GreedyRewriteConfig config;
    config.enableFolding(false);
    config.enableConstantCSE(false);
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (failed(
            applyPatternsGreedily(getOperation(), std::move(patterns), config)))
      signalPassFailure();
  }
};
} // namespace
} // namespace vrc
