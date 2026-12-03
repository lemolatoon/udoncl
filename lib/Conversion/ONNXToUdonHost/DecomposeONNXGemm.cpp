#include "VRC/Conversion/Passes.h"

#include "ONNXRewriteSupport.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_DECOMPOSEONNXGEMMPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// The transpose of a constant matrix.
DenseElementsAttr transposed(DenseElementsAttr values) {
  auto type = cast<RankedTensorType>(values.getType());
  auto result = RankedTensorType::get({type.getDimSize(1), type.getDimSize(0)},
                                      type.getElementType());
  if (values.isSplat())
    return values.reshape(result);
  int64_t rows = type.getDimSize(0), columns = type.getDimSize(1);
  SmallVector<Attribute> elements(values.getValues<Attribute>());
  SmallVector<Attribute> swapped(elements.size());
  for (int64_t row = 0; row < rows; ++row)
    for (int64_t column = 0; column < columns; ++column)
      swapped[column * rows + row] = elements[row * columns + column];
  return DenseElementsAttr::get(result, swapped);
}

/// Gemm(A, B, C) -> Add(Mul(MatMul(op(A), op(B)), alpha), beta * C).
struct DecomposeGemm : RewritePattern {
  explicit DecomposeGemm(MLIRContext *context)
      : RewritePattern("onnx.Gemm", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *gemm,
                                PatternRewriter &rewriter) const override {
    if (gemm->getNumOperands() != 3 || gemm->getNumResults() != 1)
      return rewriter.notifyMatchFailure(gemm, "not a Gemm");
    auto result = dyn_cast<RankedTensorType>(gemm->getResult(0).getType());
    auto a = dyn_cast<RankedTensorType>(gemm->getOperand(0).getType());
    auto b = dyn_cast<RankedTensorType>(gemm->getOperand(1).getType());
    if (!result || !a || !b || a.getRank() != 2 || b.getRank() != 2 ||
        result.getRank() != 2 || !result.getElementType().isF32() ||
        !a.getElementType().isF32() || !b.getElementType().isF32())
      return rewriter.notifyMatchFailure(gemm, "needs ranked f32 matrices");
    float alpha = static_cast<float>(
        onnx_rewrite::floatAttribute(gemm, "alpha").value_or(1.0));
    float beta = static_cast<float>(
        onnx_rewrite::floatAttribute(gemm, "beta").value_or(1.0));
    llvm::DenseMap<Attribute, Value> constants;
    onnx_rewrite::ONNXBuilder onnx(rewriter, gemm->getLoc(), constants);
    rewriter.setInsertionPoint(gemm);
    // op(X): X, its folded transpose (a constant), or an ONNX Transpose.
    auto operand = [&](unsigned index, StringRef attribute) -> Value {
      Value value = gemm->getOperand(index);
      if (onnx_rewrite::integerAttribute(gemm, attribute).value_or(0) == 0)
        return value;
      if (DenseElementsAttr values = onnx_rewrite::denseConstant(value))
        return onnx.constant(transposed(values));
      auto type = cast<RankedTensorType>(value.getType());
      return onnx.transpose(
          value, {1, 0},
          RankedTensorType::get({type.getDimSize(1), type.getDimSize(0)},
                                type.getElementType()));
    };
    Value left = operand(0, "transA");
    Value right = operand(1, "transB");
    Value y = onnx.create("onnx.MatMul", {left, right}, result);
    if (alpha != 1.0f)
      y = onnx.create("onnx.Mul", {y, onnx.scalar(alpha)}, result);
    Value bias = gemm->getOperand(2);
    if (!onnx_rewrite::isNone(bias)) {
      if (beta != 1.0f) {
        DenseElementsAttr values = onnx_rewrite::denseConstant(bias);
        if (values && values.getElementType().isF32()) {
          // beta * C in f32, as the run-time Mul would round it.
          SmallVector<APFloat> scaled;
          for (APFloat value : values.getValues<APFloat>()) {
            value.multiply(APFloat(beta), APFloat::rmNearestTiesToEven);
            scaled.push_back(value);
          }
          bias =
              onnx.constant(DenseElementsAttr::get(values.getType(), scaled));
        } else {
          bias = onnx.create("onnx.Mul", {bias, onnx.scalar(beta)},
                             bias.getType());
        }
      }
      y = onnx.create("onnx.Add", {y, bias}, result);
    }
    rewriter.replaceOp(gemm, y);
    return success();
  }
};

struct DecomposeONNXGemmPass
    : impl::DecomposeONNXGemmPassBase<DecomposeONNXGemmPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DecomposeGemm>(&getContext());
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
