#include "VRC/Conversion/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_RAISEARITHCONSTANTSTOONNXPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// arith.constant of a ranked tensor with dense elements -> onnx.Constant.
struct RaiseTensorConstant : OpRewritePattern<arith::ConstantOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ConstantOp constant,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(constant.getType());
    auto value = dyn_cast<DenseElementsAttr>(constant.getValue());
    if (!type || !value)
      return rewriter.notifyMatchFailure(constant, "not a dense tensor");
    OperationState state(constant.getLoc(), "onnx.Constant", ValueRange{},
                         TypeRange{type},
                         {rewriter.getNamedAttr("value", value)});
    rewriter.replaceOp(constant, rewriter.create(state)->getResults());
    return success();
  }
};

struct RaiseArithConstantsToONNXPass
    : impl::RaiseArithConstantsToONNXPassBase<RaiseArithConstantsToONNXPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<RaiseTensorConstant>(&getContext());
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
