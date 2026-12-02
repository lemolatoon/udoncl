#include "ONNXRewriteSupport.h"
#include "VRC/Conversion/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_NORMALIZEONNXGATHERINDICESPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// Gives an onnx.Gather whose constant indices include a negative one in
/// [-extent, extent) of a static axis a constant of the indices + extent.
struct NormalizeNegativeIndices : RewritePattern {
  explicit NormalizeNegativeIndices(MLIRContext *context)
      : RewritePattern("onnx.Gather", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *gather,
                                PatternRewriter &rewriter) const override {
    if (gather->getNumOperands() != 2)
      return rewriter.notifyMatchFailure(gather, "expected data and indices");
    auto data = dyn_cast<RankedTensorType>(gather->getOperand(0).getType());
    Value indices = gather->getOperand(1);
    auto indicesType = dyn_cast<RankedTensorType>(indices.getType());
    if (!data || data.getRank() == 0 || !indicesType ||
        !indicesType.hasStaticShape())
      return rewriter.notifyMatchFailure(gather, "operands are not ranked");
    int64_t axis = onnx_rewrite::integerAttribute(gather, "axis").value_or(0);
    if (axis < 0)
      axis += data.getRank();
    if (axis < 0 || axis >= data.getRank() || data.isDynamicDim(axis))
      return rewriter.notifyMatchFailure(gather, "axis extent is not static");
    int64_t extent = data.getDimSize(axis);
    std::optional<SmallVector<int64_t>> values =
        onnx_rewrite::constantIntegers(indices);
    if (!values || !llvm::any_of(*values, [](int64_t v) { return v < 0; }))
      return rewriter.notifyMatchFailure(gather, "no negative constant index");
    SmallVector<APInt> normalized;
    unsigned width = indicesType.getElementTypeBitWidth();
    for (int64_t value : *values) {
      if (value < -extent || value >= extent)
        return rewriter.notifyMatchFailure(gather, "index outside the axis");
      normalized.push_back(
          APInt(width, value < 0 ? value + extent : value, /*isSigned=*/true));
    }
    OperationState state(
        gather->getLoc(), "onnx.Constant", ValueRange{}, TypeRange{indicesType},
        {rewriter.getNamedAttr(
            "value", DenseIntElementsAttr::get(indicesType, normalized))});
    Value constant = rewriter.create(state)->getResult(0);
    rewriter.modifyOpInPlace(gather, [&] { gather->setOperand(1, constant); });
    return success();
  }
};

struct NormalizeONNXGatherIndicesPass
    : impl::NormalizeONNXGatherIndicesPassBase<NormalizeONNXGatherIndicesPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<NormalizeNegativeIndices>(&getContext());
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
