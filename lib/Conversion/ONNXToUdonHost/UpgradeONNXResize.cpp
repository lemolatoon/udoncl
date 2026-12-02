#include "VRC/Conversion/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_UPGRADEONNXRESIZEPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// Rewrites onnx.ResizeV13 or onnx.ResizeV18 (X, roi, scales, sizes) as
/// onnx.Resize with the same operands, result type and attributes, adding
/// the opset 19 attributes Resize 13 lacks with the values that keep its
/// meaning.
struct UpgradeResize : RewritePattern {
  UpgradeResize(StringRef name, MLIRContext *context)
      : RewritePattern(name, /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *resize,
                                PatternRewriter &rewriter) const override {
    if (resize->getNumOperands() != 4 || resize->getNumResults() != 1)
      return rewriter.notifyMatchFailure(resize,
                                         "expected X, roi, scales, sizes");
    NamedAttrList attributes(resize->getAttrDictionary());
    if (!attributes.get("antialias"))
      attributes.set("antialias", rewriter.getIntegerAttr(
                                      rewriter.getIntegerType(64, true), 0));
    if (!attributes.get("keep_aspect_ratio_policy"))
      attributes.set("keep_aspect_ratio_policy",
                     rewriter.getStringAttr("stretch"));
    OperationState state(resize->getLoc(), "onnx.Resize", resize->getOperands(),
                         resize->getResultTypes(), attributes.getAttrs());
    rewriter.replaceOp(resize, rewriter.create(state)->getResults());
    return success();
  }
};

struct UpgradeONNXResizePass
    : impl::UpgradeONNXResizePassBase<UpgradeONNXResizePass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<UpgradeResize>("onnx.ResizeV13", &getContext());
    patterns.add<UpgradeResize>("onnx.ResizeV18", &getContext());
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
