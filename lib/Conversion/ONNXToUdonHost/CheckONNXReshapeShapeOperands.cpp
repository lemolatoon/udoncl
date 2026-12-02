#include "VRC/Conversion/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include <optional>
#include <string>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_CHECKONNXRESHAPESHAPEOPERANDSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
bool hasStaticLength(Type type) {
  auto ranked = dyn_cast<RankedTensorType>(type);
  return ranked && ranked.getRank() == 1 && !ranked.isDynamicDim(0);
}

/// The ONNX name of a graph input, or its position.
std::string inputName(BlockArgument argument) {
  if (auto function =
          dyn_cast<FunctionOpInterface>(argument.getOwner()->getParentOp()))
    if (auto name = function.getArgAttrOfType<StringAttr>(
            argument.getArgNumber(), "onnx.name"))
      return name.str();
  return "#" + std::to_string(argument.getArgNumber());
}

/// Why the shape operand of a Reshape can never get a known length, or
/// nothing.
std::optional<std::string> unknownLength(Value shape) {
  if (auto argument = dyn_cast<BlockArgument>(shape)) {
    if (hasStaticLength(argument.getType()))
      return std::nullopt;
    std::string type;
    llvm::raw_string_ostream stream(type);
    stream << argument.getType();
    return "it is graph input '" + inputName(argument) + "' of type '" + type +
           "'";
  }
  Operation *producer = shape.getDefiningOp();
  if (!producer || producer->getName().getStringRef() != "onnx.Shape" ||
      producer->getNumOperands() != 1)
    return std::nullopt;
  auto argument = dyn_cast<BlockArgument>(producer->getOperand(0));
  if (!argument || !isa<UnrankedTensorType>(argument.getType()))
    return std::nullopt;
  return "it is the Shape of graph input '" + inputName(argument) +
         "' of unknown rank";
}

struct CheckONNXReshapeShapeOperandsPass
    : impl::CheckONNXReshapeShapeOperandsPassBase<
          CheckONNXReshapeShapeOperandsPass> {
  void runOnOperation() override {
    WalkResult result = getOperation().walk([](Operation *op) {
      if (op->getName().getStringRef() != "onnx.Reshape" ||
          op->getNumOperands() != 2)
        return WalkResult::advance();
      if (std::optional<std::string> reason =
              unknownLength(op->getOperand(1))) {
        op->emitError("ONNX Reshape shape operand has no known length: ")
            << *reason;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};
} // namespace
} // namespace vrc
