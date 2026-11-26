#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/Dialect/ONNX/ElementsAttr/DisposableElementsAttr.hpp"

using namespace mlir;

namespace {
bool named(Operation *operation, StringRef name) {
  return operation && operation->getName().getStringRef() == name;
}

Value otherOperand(Operation *operation, Value value) {
  if (!operation || operation->getNumOperands() != 2)
    return {};
  if (operation->getOperand(0) == value)
    return operation->getOperand(1);
  if (operation->getOperand(1) == value)
    return operation->getOperand(0);
  return {};
}

DenseElementsAttr denseConstant(Value value) {
  Operation *operation = value.getDefiningOp();
  if (!named(operation, "onnx.Constant"))
    return {};
  if (auto dense = operation->getAttrOfType<DenseElementsAttr>("value"))
    return dense;
  if (auto disposable =
          operation->getAttrOfType<DisposableElementsAttr>("value"))
    return disposable.toDenseElementsAttr();
  return {};
}

bool isScalarFloatConstant(Value value, double expected) {
  DenseElementsAttr dense = denseConstant(value);
  if (!dense || dense.getNumElements() != 1 ||
      !isa<FloatType>(dense.getElementType()))
    return false;
  return dense.getSplatValue<APFloat>().convertToDouble() == expected;
}

bool hasLastAxisReduction(Operation *operation) {
  if (!named(operation, "onnx.ReduceMeanV13"))
    return false;
  bool keepDimensions = true;
  if (auto keep = operation->getAttrOfType<IntegerAttr>("keepdims"))
    keepDimensions = keep.getInt() != 0;
  if (!keepDimensions)
    return false;
  if (auto axes = operation->getAttrOfType<DenseI64ArrayAttr>("axes"))
    return axes.size() == 1 && axes[0] == -1;
  if (auto axes = operation->getAttrOfType<ArrayAttr>("axes"))
    return axes.size() == 1 && cast<IntegerAttr>(axes[0]).getInt() == -1;
  return false;
}

bool isSquareOf(Operation *operation, Value input) {
  if (named(operation, "onnx.Mul"))
    return operation->getNumOperands() == 2 &&
           operation->getOperand(0) == input &&
           operation->getOperand(1) == input;
  return named(operation, "onnx.Pow") && operation->getNumOperands() == 2 &&
         operation->getOperand(0) == input &&
         isScalarFloatConstant(operation->getOperand(1), 2.0);
}

struct RMSNormMatch {
  Value input;
  Value weight;
  Value epsilon;
};

std::optional<RMSNormMatch> matchRMSNorm(Operation *root) {
  if (!named(root, "onnx.Mul") || root->getNumResults() != 1)
    return std::nullopt;
  for (unsigned normalizedIndex = 0; normalizedIndex != 2; ++normalizedIndex) {
    Value normalized = root->getOperand(normalizedIndex);
    Value weight = root->getOperand(1 - normalizedIndex);
    Operation *normalize = normalized.getDefiningOp();
    auto weightType = dyn_cast<RankedTensorType>(weight.getType());
    if (!named(normalize, "onnx.Mul") || !weightType ||
        !weightType.hasStaticShape() || weightType.getRank() == 0)
      continue;
    for (unsigned inputIndex = 0; inputIndex != 2; ++inputIndex) {
      Value input = normalize->getOperand(inputIndex);
      Value reciprocal = normalize->getOperand(1 - inputIndex);
      Operation *divide = reciprocal.getDefiningOp();
      if (!named(divide, "onnx.Div") || divide->getNumOperands() != 2 ||
          !isScalarFloatConstant(divide->getOperand(0), 1.0))
        continue;
      Operation *squareRoot = divide->getOperand(1).getDefiningOp();
      if (!named(squareRoot, "onnx.Sqrt") || squareRoot->getNumOperands() != 1)
        continue;
      Operation *add = squareRoot->getOperand(0).getDefiningOp();
      if (!named(add, "onnx.Add"))
        continue;
      Operation *mean = nullptr;
      Value epsilon;
      for (unsigned meanIndex = 0; meanIndex != 2; ++meanIndex) {
        Operation *candidate = add->getOperand(meanIndex).getDefiningOp();
        Value candidateEpsilon = add->getOperand(1 - meanIndex);
        DenseElementsAttr epsilonConstant = denseConstant(candidateEpsilon);
        if (hasLastAxisReduction(candidate) && epsilonConstant &&
            epsilonConstant.getNumElements() == 1 &&
            isa<FloatType>(epsilonConstant.getElementType())) {
          mean = candidate;
          epsilon = candidateEpsilon;
          break;
        }
      }
      if (!mean || mean->getNumOperands() != 1)
        continue;
      Operation *square = mean->getOperand(0).getDefiningOp();
      if (!isSquareOf(square, input))
        continue;
      return RMSNormMatch{input, weight, epsilon};
    }
  }
  return std::nullopt;
}

/// Replaces a generic ONNX RMS normalization subgraph rooted at its final
/// weight multiplication with the public RmsNorm library operation.
struct RMSNormPattern : RewritePattern {
  explicit RMSNormPattern(MLIRContext *context)
      : RewritePattern("onnx.Mul", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *root,
                                PatternRewriter &rewriter) const override {
    auto match = matchRMSNorm(root);
    if (!match)
      return rewriter.notifyMatchFailure(root, "not an RMS normalization");
    OperationState state(root->getLoc(), "onnx.Custom");
    state.addOperands({match->input, match->weight, match->epsilon});
    state.addTypes(root->getResultTypes());
    state.addAttribute("function_name", rewriter.getStringAttr("RmsNorm"));
    state.addAttribute("domain_name",
                       rewriter.getStringAttr("com.lemolatoon.udoncl"));
    Operation *replacement = rewriter.create(state);
    rewriter.replaceOp(root, replacement->getResults());
    return success();
  }
};

StringRef stringAttribute(Operation *operation, StringRef name) {
  if (auto attribute = operation->getAttrOfType<StringAttr>(name))
    return attribute.getValue();
  return {};
}

bool isCustom(Operation *operation, StringRef domain, StringRef function) {
  return named(operation, "onnx.Custom") &&
         stringAttribute(operation, "domain_name") == domain &&
         stringAttribute(operation, "function_name") == function;
}

/// The RmsNorm library operation over the last axis of `input`, whose
/// epsilon operand is a scalar constant.
Value createRmsNorm(PatternRewriter &rewriter, Location location, Value input,
                    Value weight, FloatAttr epsilon) {
  auto scalar = RankedTensorType::get({}, rewriter.getF32Type());
  OperationState constant(location, "onnx.Constant");
  constant.addAttribute("value",
                        DenseElementsAttr::get(scalar, epsilon.getValue()));
  constant.addTypes(scalar);
  Value epsilonValue = rewriter.create(constant)->getResult(0);
  OperationState state(location, "onnx.Custom");
  state.addOperands({input, weight, epsilonValue});
  state.addTypes(input.getType());
  state.addAttribute("function_name", rewriter.getStringAttr("RmsNorm"));
  state.addAttribute("domain_name",
                     rewriter.getStringAttr("com.lemolatoon.udoncl"));
  return rewriter.create(state)->getResult(0);
}

/// Whether `normalization` (ONNX Runtime SimplifiedLayerNormalization or
/// SkipSimplifiedLayerNormalization, contrib_defs.cc) normalizes the last
/// axis of a static f32 `input` with a constant f32 weight of that extent,
/// in float (stash_type 1), and returns its epsilon.
FloatAttr lastAxisRmsNorm(Operation *normalization, Value input, Value weight) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto weightType = dyn_cast<RankedTensorType>(weight.getType());
  auto epsilon = normalization->getAttrOfType<FloatAttr>("epsilon");
  auto axis = normalization->getAttrOfType<IntegerAttr>("axis");
  auto stash = normalization->getAttrOfType<IntegerAttr>("stash_type");
  if (!inputType || !weightType || !inputType.hasStaticShape() ||
      inputType.getRank() < 1 || !inputType.getElementType().isF32() ||
      !weightType.hasStaticShape() || weightType.getRank() != 1 ||
      !weightType.getElementType().isF32() ||
      weightType.getDimSize(0) != inputType.getShape().back() ||
      normalization->getResult(0).getType() != inputType ||
      (axis && axis.getInt() != -1 &&
       axis.getInt() != inputType.getRank() - 1) ||
      (stash && stash.getInt() != 1))
    return {};
  // RmsNorm takes its epsilon as a float; the default is the schema's.
  if (!epsilon)
    return FloatAttr::get(Float32Type::get(normalization->getContext()), 1e-5);
  return FloatAttr::get(Float32Type::get(normalization->getContext()),
                        epsilon.getValueAsDouble());
}

/// SimplifiedLayerNormalization(X, scale) over the last axis is
/// X / sqrt(mean(X^2) + epsilon) * scale, the RmsNorm library operation.
struct SimplifiedLayerNormalizationPattern : RewritePattern {
  explicit SimplifiedLayerNormalizationPattern(MLIRContext *context)
      : RewritePattern("onnx.Custom", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *root,
                                PatternRewriter &rewriter) const override {
    if ((!isCustom(root, "", "SimplifiedLayerNormalization") &&
         !isCustom(root, "com.microsoft", "SimplifiedLayerNormalization")) ||
        root->getNumOperands() != 2 || root->getNumResults() < 1)
      return rewriter.notifyMatchFailure(root, "not a simplified norm");
    for (Value statistic : root->getResults().drop_front())
      if (!statistic.use_empty())
        return rewriter.notifyMatchFailure(root, "statistics are used");
    FloatAttr epsilon =
        lastAxisRmsNorm(root, root->getOperand(0), root->getOperand(1));
    if (!epsilon)
      return rewriter.notifyMatchFailure(root, "not over the last axis");
    Value result = createRmsNorm(rewriter, root->getLoc(), root->getOperand(0),
                                 root->getOperand(1), epsilon);
    rewriter.replaceAllUsesWith(root->getResult(0), result);
    rewriter.eraseOp(root);
    return success();
  }
};

/// SkipSimplifiedLayerNormalization(input, skip, gamma) normalizes
/// input + skip as SimplifiedLayerNormalization does; its optional output 3
/// is that sum. ONNX Runtime forms the sum first even when input and skip
/// are one value, so the rewrite does too.
struct SkipSimplifiedLayerNormalizationPattern : RewritePattern {
  explicit SkipSimplifiedLayerNormalizationPattern(MLIRContext *context)
      : RewritePattern("onnx.Custom", /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *root,
                                PatternRewriter &rewriter) const override {
    if (!isCustom(root, "com.microsoft", "SkipSimplifiedLayerNormalization") ||
        root->getNumOperands() != 3 || root->getNumResults() < 1)
      return rewriter.notifyMatchFailure(root, "not a skip simplified norm");
    for (unsigned index = 1; index < std::min(3u, root->getNumResults());
         ++index)
      if (!root->getResult(index).use_empty())
        return rewriter.notifyMatchFailure(root, "statistics are used");
    Value input = root->getOperand(0);
    Value skip = root->getOperand(1);
    if (input.getType() != skip.getType())
      return rewriter.notifyMatchFailure(root, "skip broadcasts");
    FloatAttr epsilon = lastAxisRmsNorm(root, input, root->getOperand(2));
    if (!epsilon)
      return rewriter.notifyMatchFailure(root, "not over the last axis");
    OperationState add(root->getLoc(), "onnx.Add");
    add.addOperands({input, skip});
    add.addTypes(input.getType());
    Value sum = rewriter.create(add)->getResult(0);
    Value result = createRmsNorm(rewriter, root->getLoc(), sum,
                                 root->getOperand(2), epsilon);
    rewriter.replaceAllUsesWith(root->getResult(0), result);
    if (root->getNumResults() > 3)
      rewriter.replaceAllUsesWith(root->getResult(3), sum);
    rewriter.eraseOp(root);
    return success();
  }
};

struct CanonicalizeONNXLibraryPatternsPass
    : PassWrapper<CanonicalizeONNXLibraryPatternsPass,
                  OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      CanonicalizeONNXLibraryPatternsPass)
  StringRef getArgument() const final {
    return "udoncl-canonicalize-onnx-library-patterns";
  }
  StringRef getDescription() const final {
    return "Canonicalize generic ONNX subgraphs to public Udon library ops";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<RMSNormPattern, SimplifiedLayerNormalizationPattern,
                 SkipSimplifiedLayerNormalizationPattern>(&getContext());
    // The replaced subgraph becomes trivially dead and is erased by the
    // driver. Folding stays disabled so this pass only performs the library
    // pattern rewrites.
    GreedyRewriteConfig config;
    config.enableFolding(false);
    config.enableConstantCSE(false);
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (failed(
            applyPatternsGreedily(getOperation(), std::move(patterns), config)))
      signalPassFailure();
  }
};

static PassRegistration<CanonicalizeONNXLibraryPatternsPass> registration;
} // namespace
