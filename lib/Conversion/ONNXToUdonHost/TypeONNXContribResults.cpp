// Gives the results of ONNX Runtime contrib operators the element type their
// contract defines.
//
// The ONNX-MLIR importer types every result of a custom-domain node with the
// element type of the node's first input ("The type inference may go wrong
// if the element type of the output of CustomOp is not the same as the first
// input", FrontendDialectTransformer.cpp ImportCustomNode), and every later
// node with the element type its importer type map copies from an operand.
// com.microsoft::GatherBlockQuantized gathers packed integers but returns
// the element type of its scales (ONNX Runtime contrib_defs.cc, type
// constraint T2), so the importer types the embedding of a quantized decoder
// as ui8, and the float operators after it fail verification.

#include "VRC/Conversion/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_TYPEONNXCONTRIBRESULTSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
StringRef stringAttribute(Operation *operation, StringRef name) {
  if (auto attribute = operation->getAttrOfType<StringAttr>(name))
    return attribute.getValue();
  return {};
}

bool isCustom(Operation *operation, StringRef domain, StringRef function) {
  return operation->getName().getStringRef() == "onnx.Custom" &&
         stringAttribute(operation, "domain_name") == domain &&
         stringAttribute(operation, "function_name") == function;
}

/// The element type the contract of a contrib operator gives its result 0,
/// when it is not the element type of its first input.
Type contractElementType(Operation *operation) {
  if (isCustom(operation, "com.microsoft", "GatherBlockQuantized") &&
      operation->getNumOperands() >= 3)
    if (auto scales = dyn_cast<TensorType>(operation->getOperand(2).getType()))
      return scales.getElementType();
  // The frontend's packed DequantizeLinear returns the scale's type.
  if (isCustom(operation, "com.lemolatoon.udoncl", "UdonclDequantizeLinear") &&
      operation->getNumOperands() >= 2)
    if (auto scale = dyn_cast<TensorType>(operation->getOperand(1).getType()))
      return scale.getElementType();
  return {};
}

/// Operators whose importer type map copies the element type of operand 0
/// to every result (ONNX type constraint T shared by input 0 and the
/// outputs). A custom node is typed that way by the importer as well.
bool copiesFirstOperandType(Operation *operation) {
  StringRef name = operation->getName().getStringRef();
  if (!name.consume_front("onnx."))
    return false;
  return llvm::StringSwitch<bool>(name)
      .Cases({"Custom", "Add", "Sub", "Mul", "Div", "Neg", "Sigmoid"}, true)
      .Cases({"Relu", "Tanh", "Sqrt", "Exp", "Pow", "Reshape"}, true)
      .Cases({"Transpose", "Split", "Slice", "Concat", "Unsqueeze"}, true)
      .Cases({"Squeeze", "Expand", "Identity", "Conv", "MatMul"}, true)
      .Cases({"Softmax", "Gather", "Flatten", "ReduceMean"}, true)
      .Cases({"ReduceMeanV13", "ReduceSum"}, true)
      .Default(false);
}

Type withElementType(Type type, Type element) {
  if (auto ranked = dyn_cast<RankedTensorType>(type))
    return RankedTensorType::get(ranked.getShape(), element,
                                 ranked.getEncoding());
  if (isa<UnrankedTensorType>(type))
    return UnrankedTensorType::get(element);
  return {};
}

struct TypeONNXContribResultsPass
    : impl::TypeONNXContribResultsPassBase<TypeONNXContribResultsPass> {
  void runOnOperation() override {
    // The element type each retyped value had before, so a later result
    // that copied it can be recognized.
    llvm::DenseMap<Value, Type> previous;
    getOperation().walk([&](Operation *operation) {
      if (Type element = contractElementType(operation)) {
        Value result = operation->getResult(0);
        auto type = cast<TensorType>(result.getType());
        // The importer typed every reader with the element type of the
        // first input, even when it gave a graph output its declared type
        // afterwards.
        Type imported = cast<TensorType>(operation->getOperand(0).getType())
                            .getElementType();
        if (imported != element)
          previous[result] = imported;
        if (type.getElementType() != element)
          result.setType(withElementType(type, element));
        // Its result has the shape of the values it unpacks.
        if (isCustom(operation, "com.lemolatoon.udoncl",
                     "UdonclDequantizeLinear"))
          if (auto shape = operation->getAttrOfType<ArrayAttr>("shape")) {
            SmallVector<int64_t> extents;
            for (Attribute extent : shape)
              extents.push_back(cast<IntegerAttr>(extent).getInt());
            result.setType(RankedTensorType::get(extents, element));
          }
        return;
      }
      if (operation->getNumOperands() == 0 ||
          !copiesFirstOperandType(operation))
        return;
      Value source = operation->getOperand(0);
      auto found = previous.find(source);
      if (found == previous.end())
        return;
      Type element = cast<TensorType>(source.getType()).getElementType();
      for (Value result : operation->getResults()) {
        auto type = dyn_cast<TensorType>(result.getType());
        // A graph output already has its declared type, but its readers
        // were typed from the copied one.
        if (!type || (type.getElementType() != found->second &&
                      type.getElementType() != element))
          continue;
        previous[result] = found->second;
        if (type.getElementType() != element)
          result.setType(withElementType(type, element));
      }
    });
  }
};
} // namespace
} // namespace vrc
