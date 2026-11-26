// Rewrites a depthwise 1-D ONNX Conv into pointwise operators.
//
// With group == C input channels == C output channels, one input channel per
// group, no padding and unit strides and dilations, Conv(X[N, C, L],
// W[C, 1, K], B[C]) is, for every output position t < L - K + 1,
//
//   Y[n, c, t] = sum_{k < K} X[n, c, t + k] * W[c, 0, k] + B[c].
//
// Each term is a Slice of X along the length axis times the weight column
// W[:, 0, k] broadcast as a [C, 1] constant; the terms are added in
// ascending k and the bias last. The Device fuses the Slices, products and
// sums into one kernel, which is how the LFM2 short convolution (K = 3,
// C = 2048) runs without a convolution kernel.

#include "VRC/Conversion/Passes.h"

#include "ONNXRewriteSupport.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_DECOMPOSEONNXDEPTHWISECONVPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
SmallVector<int64_t> integerArray(Operation *operation, StringRef name) {
  SmallVector<int64_t> values;
  if (auto array = operation->getAttrOfType<ArrayAttr>(name))
    for (Attribute value : array)
      if (auto integer = dyn_cast<IntegerAttr>(value))
        values.push_back(integer.getInt());
  return values;
}

bool allEqual(ArrayRef<int64_t> values, int64_t expected) {
  return llvm::all_of(values, [&](int64_t value) { return value == expected; });
}

/// Column k of the constant weight W[C, 1, K] as a [C, 1] constant.
DenseElementsAttr weightColumn(DenseElementsAttr weight, int64_t channels,
                               int64_t kernel, int64_t k) {
  SmallVector<APFloat> column;
  auto values = weight.getValues<APFloat>();
  for (int64_t channel = 0; channel < channels; ++channel)
    column.push_back(values[channel * kernel + k]);
  return DenseElementsAttr::get(
      RankedTensorType::get({channels, 1}, weight.getElementType()), column);
}

struct DecomposeONNXDepthwiseConvPass
    : impl::DecomposeONNXDepthwiseConvPassBase<DecomposeONNXDepthwiseConvPass> {
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      llvm::DenseMap<Attribute, Value> constants;
      SmallVector<Operation *> convolutions;
      function.walk([&](Operation *operation) {
        if (operation->getName().getStringRef() == "onnx.Conv")
          convolutions.push_back(operation);
      });
      for (Operation *conv : convolutions)
        rewrite(conv, constants);
    }
  }

  static void rewrite(Operation *conv,
                      llvm::DenseMap<Attribute, Value> &constants) {
    if (conv->getNumOperands() < 2 || conv->getNumResults() != 1)
      return;
    auto input = dyn_cast<RankedTensorType>(conv->getOperand(0).getType());
    auto result = dyn_cast<RankedTensorType>(conv->getResult(0).getType());
    DenseElementsAttr weight = onnx_rewrite::denseConstant(conv->getOperand(1));
    Value biasValue =
        conv->getNumOperands() > 2 ? conv->getOperand(2) : Value();
    DenseElementsAttr bias;
    if (!onnx_rewrite::isNone(biasValue)) {
      bias = onnx_rewrite::denseConstant(biasValue);
      if (!bias)
        return;
    }
    if (!input || !result || !weight || input.getRank() != 3 ||
        !input.getElementType().isF32() || !weight.getElementType().isF32() ||
        input.isDynamicDim(1) || input.isDynamicDim(2))
      return;
    auto weightType = cast<RankedTensorType>(weight.getType());
    int64_t channels = input.getDimSize(1);
    int64_t length = input.getDimSize(2);
    if (weightType.getRank() != 3 || weightType.getDimSize(0) != channels ||
        weightType.getDimSize(1) != 1)
      return;
    int64_t kernel = weightType.getDimSize(2);
    int64_t outputLength = length - kernel + 1;
    StringRef autoPad = onnx_rewrite::stringAttribute(conv, "auto_pad");
    SmallVector<int64_t> kernelShape = integerArray(conv, "kernel_shape");
    if (onnx_rewrite::integerAttribute(conv, "group").value_or(1) != channels ||
        (!autoPad.empty() && autoPad != "NOTSET" && autoPad != "VALID") ||
        !allEqual(integerArray(conv, "pads"), 0) ||
        !allEqual(integerArray(conv, "strides"), 1) ||
        !allEqual(integerArray(conv, "dilations"), 1) ||
        (!kernelShape.empty() &&
         (kernelShape.size() != 1 || kernelShape[0] != kernel)) ||
        outputLength < 1 || (bias && bias.getNumElements() != channels))
      return;
    SmallVector<int64_t> outputShape{input.getDimSize(0), channels,
                                     outputLength};
    auto outputType =
        RankedTensorType::get(outputShape, input.getElementType());
    if (result.hasStaticShape() && result != outputType)
      return;

    OpBuilder builder(conv);
    onnx_rewrite::ONNXBuilder onnx(builder, conv->getLoc(), constants);
    Value sum;
    for (int64_t k = 0; k < kernel; ++k) {
      Value window =
          onnx.slice(conv->getOperand(0), 2, k, k + outputLength, outputType);
      Value term = onnx.create(
          "onnx.Mul",
          {window, onnx.constant(weightColumn(weight, channels, kernel, k))},
          outputType);
      sum = sum ? onnx.create("onnx.Add", {sum, term}, outputType) : term;
    }
    if (bias) {
      auto biasType =
          RankedTensorType::get({channels, 1}, bias.getElementType());
      sum = onnx.create(
          "onnx.Add", {sum, onnx.constant(bias.reshape(biasType))}, outputType);
    }
    conv->getResult(0).replaceAllUsesWith(sum);
    conv->erase();
  }
};
} // namespace
} // namespace vrc
