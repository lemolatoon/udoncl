#include "VRC/Conversion/Passes.h"

#include "ONNXRewriteSupport.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_FOLDONNXREDUCEMEANAXESPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// onnx.ReduceMean (opset 18) with constant or absent axes -> the identity
/// (empty axes with noop_with_empty_axes) or onnx.ReduceMeanV13 with the
/// axes as its attribute (none: every axis).
struct FoldReduceMeanAxes : RewritePattern {
  explicit FoldReduceMeanAxes(MLIRContext *context)
      : RewritePattern("onnx.ReduceMean", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *reduce,
                                PatternRewriter &rewriter) const override {
    if (reduce->getNumOperands() != 2 || reduce->getNumResults() != 1)
      return rewriter.notifyMatchFailure(reduce, "expected data and axes");
    Value axesValue = reduce->getOperand(1);
    SmallVector<int64_t> axes;
    if (!onnx_rewrite::isNone(axesValue)) {
      std::optional<SmallVector<int64_t>> values =
          onnx_rewrite::constantIntegers(axesValue);
      if (!values)
        return rewriter.notifyMatchFailure(reduce, "axes are not constant");
      axes = *values;
    }
    Operation *axesOp = axesValue ? axesValue.getDefiningOp() : nullptr;
    int64_t keepdims =
        onnx_rewrite::integerAttribute(reduce, "keepdims").value_or(1);
    int64_t noop =
        onnx_rewrite::integerAttribute(reduce, "noop_with_empty_axes")
            .value_or(0);
    if (axes.empty() && noop != 0) {
      if (reduce->getOperand(0).getType() != reduce->getResult(0).getType())
        return rewriter.notifyMatchFailure(reduce, "identity changes type");
      rewriter.replaceOp(reduce, reduce->getOperand(0));
    } else {
      SmallVector<NamedAttribute> attributes;
      if (!axes.empty())
        attributes.push_back(
            rewriter.getNamedAttr("axes", rewriter.getI64ArrayAttr(axes)));
      attributes.push_back(rewriter.getNamedAttr(
          "keepdims", rewriter.getIntegerAttr(rewriter.getIntegerType(64, true),
                                              keepdims)));
      for (NamedAttribute attribute : reduce->getDiscardableAttrs())
        attributes.push_back(attribute);
      OperationState state(reduce->getLoc(), "onnx.ReduceMeanV13",
                           ValueRange{reduce->getOperand(0)},
                           reduce->getResultTypes(), attributes);
      rewriter.replaceOp(reduce, rewriter.create(state)->getResults());
    }
    if (axesOp && axesOp->use_empty())
      rewriter.eraseOp(axesOp);
    return success();
  }
};

struct FoldONNXReduceMeanAxesPass
    : impl::FoldONNXReduceMeanAxesPassBase<FoldONNXReduceMeanAxesPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldReduceMeanAxes>(&getContext());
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
