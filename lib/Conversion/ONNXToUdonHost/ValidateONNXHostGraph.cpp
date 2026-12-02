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
/// Why neither the Host nor the Device path computes `node` as ONNX
/// defines it, or nothing. Both run a Conv through the UdonDNN convolution
/// contract, which takes no bias and no group count and needs explicit
/// padding, so such a Conv is rejected instead of being computed without
/// them.
std::optional<std::string> unsupportedOperatorContract(const NodeRecord &node) {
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
              unsupportedOperatorContract(node)) {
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
