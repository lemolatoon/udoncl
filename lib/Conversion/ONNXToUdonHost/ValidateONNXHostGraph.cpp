#include "ONNXHostGraph.h"
#include "ONNXHostPlan.h"
#include "VRC/Conversion/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_VALIDATEONNXHOSTGRAPHPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// The ONNX LayerNormalization contract the Device implements: a bias, the
/// float32 statistics of stash_type 1, and scale and bias that broadcast to
/// the input (as the operator's function body multiplies and adds them).
std::optional<std::string> unsupportedLayerNorm(const GraphRecord &graph,
                                                const NodeRecord &node) {
  if (node.inputs.size() < 3 || node.inputs[2] < 0)
    return std::string(
        "ONNX LayerNormalization without a bias input is not supported");
  if (int64_t stash = integerAttribute(node, "stash_type", 1); stash != 1)
    return ("ONNX LayerNormalization with stash_type " + llvm::Twine(stash) +
            " is not supported")
        .str();
  RankedTensorType input = graph.tensors[node.inputs[0]].type;
  int64_t axis = integerAttribute(node, "axis", -1);
  if (axis < 0)
    axis += input.getRank();
  if (axis < 0 || axis >= input.getRank())
    return std::string("ONNX LayerNormalization axis is outside its input");
  for (unsigned operand : {1u, 2u}) {
    RankedTensorType type = graph.tensors[node.inputs[operand]].type;
    int64_t offset = input.getRank() - type.getRank();
    bool broadcasts = offset >= 0;
    for (int64_t index = 0; broadcasts && index < type.getRank(); ++index)
      broadcasts = type.getDimSize(index) == 1 ||
                   type.getDimSize(index) == input.getDimSize(index + offset);
    if (!broadcasts)
      return std::string("ONNX LayerNormalization scale and bias must "
                         "broadcast to its input");
  }
  return std::nullopt;
}

/// Why no path computes `node` as ONNX defines it, or nothing. Both the
/// Host and the Device run a Conv through the UdonDNN convolution contract,
/// which takes no bias and no group count and needs explicit padding, so
/// such a Conv is rejected instead of being computed without them.
std::optional<std::string> unsupportedOperatorContract(const GraphRecord &graph,
                                                       const NodeRecord &node) {
  if (node.operation == "LayerNormalization")
    return unsupportedLayerNorm(graph, node);
  if (node.operation == "Resize") {
    std::string reason;
    if (failed(deviceResizeAxes(graph, node, &reason)))
      return reason;
    return std::nullopt;
  }
  if (node.operation == "ReduceMeanV13" || node.operation == "ReduceMean") {
    std::string reason;
    if (failed(deviceReduceMean(graph, node, &reason)))
      return reason;
    return std::nullopt;
  }
  if (node.operation == "DequantizeLinear") {
    std::string reason;
    if (failed(deviceDequantize(graph, node, &reason)))
      return reason;
    return std::nullopt;
  }
  if (node.operation != "Conv")
    return std::nullopt;
  if (node.inputs.size() > 2 && node.inputs[2] >= 0)
    return std::string("ONNX Conv with a bias input is not supported");
  if (int64_t group = integerAttribute(node, "group", 1); group != 1)
    return ("ONNX Conv with group " + llvm::Twine(group) + " is not supported")
        .str();
  if (node.attributes)
    if (auto autoPad = node.attributes.getAs<StringAttr>("auto_pad"))
      if (autoPad.getValue() != "NOTSET" && autoPad.getValue() != "VALID")
        return ("ONNX Conv with auto_pad " + autoPad.getValue() +
                " is not supported")
            .str();
  return std::nullopt;
}

struct ValidateONNXHostGraphPass
    : impl::ValidateONNXHostGraphPassBase<ValidateONNXHostGraphPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<GraphRecord> graph = readONNXHostGraph(module);
    if (failed(graph)) {
      signalPassFailure();
      return;
    }
    // Every node must be computable as ONNX defines it.
    for (const NodeRecord &node : graph->nodes)
      if (std::optional<std::string> reason =
              unsupportedOperatorContract(*graph, node)) {
        emitError(node.location.value_or(module.getLoc())) << *reason;
        signalPassFailure();
        return;
      }
    // Every node that reads or writes a tensor with an axis of a bounded
    // dimension must support its run-time extent.
    for (const NodeRecord &node : graph->nodes)
      if (std::optional<std::string> reason =
              unsupportedDynamicExtent(*graph, node)) {
        emitError(node.location.value_or(module.getLoc())) << *reason;
        signalPassFailure();
        return;
      }
    module->setAttr(hostGraphValidatedAttr, UnitAttr::get(module.getContext()));
  }
};
} // namespace
} // namespace vrc
