#ifndef VRC_CONVERSION_ONNXTOUDONHOST_ONNXREWRITESUPPORT_H
#define VRC_CONVERSION_ONNXTOUDONHOST_ONNXREWRITESUPPORT_H

// Helpers of the ONNX-dialect passes that rewrite an operator into operators
// UdonCL lowers. They build generic ONNX operations by name, as the other
// ONNX passes do, and share one constant per function and value.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "src/Dialect/ONNX/ElementsAttr/DisposableElementsAttr.hpp"
#include "llvm/ADT/DenseMap.h"

#include <optional>

namespace vrc::onnx_rewrite {
inline llvm::StringRef stringAttribute(mlir::Operation *operation,
                                       llvm::StringRef name) {
  if (auto attribute = operation->getAttrOfType<mlir::StringAttr>(name))
    return attribute.getValue();
  return {};
}

inline bool isCustom(mlir::Operation *operation, llvm::StringRef domain,
                     llvm::StringRef function) {
  return operation->getName().getStringRef() == "onnx.Custom" &&
         stringAttribute(operation, "domain_name") == domain &&
         stringAttribute(operation, "function_name") == function;
}

inline std::optional<int64_t> integerAttribute(mlir::Operation *operation,
                                               llvm::StringRef name) {
  if (auto attribute = operation->getAttrOfType<mlir::IntegerAttr>(name))
    return attribute.getInt();
  return std::nullopt;
}

inline std::optional<double> floatAttribute(mlir::Operation *operation,
                                            llvm::StringRef name) {
  if (auto attribute = operation->getAttrOfType<mlir::FloatAttr>(name))
    return attribute.getValueAsDouble();
  return std::nullopt;
}

/// The value of an onnx.Constant or arith.constant tensor.
inline mlir::DenseElementsAttr denseConstant(mlir::Value value) {
  mlir::Operation *operation = value ? value.getDefiningOp() : nullptr;
  if (!operation)
    return {};
  llvm::StringRef name = operation->getName().getStringRef();
  if (name != "onnx.Constant" && name != "arith.constant")
    return {};
  if (auto dense = operation->getAttrOfType<mlir::DenseElementsAttr>("value"))
    return dense;
  if (auto disposable =
          operation->getAttrOfType<mlir::DisposableElementsAttr>("value"))
    return disposable.toDenseElementsAttr();
  return {};
}

/// The values of an integer constant tensor.
inline std::optional<llvm::SmallVector<int64_t>>
constantIntegers(mlir::Value value) {
  mlir::DenseElementsAttr dense = denseConstant(value);
  if (!dense || !mlir::isa<mlir::IntegerType>(dense.getElementType()))
    return std::nullopt;
  llvm::SmallVector<int64_t> values;
  for (const llvm::APInt &element : dense.getValues<llvm::APInt>())
    values.push_back(element.getSExtValue());
  return values;
}

inline bool isNone(mlir::Value value) {
  return !value || mlir::isa<mlir::NoneType>(value.getType());
}

/// Gives `function` the result types its terminator returns, after a
/// rewrite replaced a returned value by one of a more precise type.
inline void updateResultTypes(mlir::func::FuncOp function) {
  mlir::Operation *terminator = function.getBody().back().getTerminator();
  if (!terminator || terminator->getOperandTypes() == function.getResultTypes())
    return;
  function.setType(mlir::FunctionType::get(function.getContext(),
                                           function.getArgumentTypes(),
                                           terminator->getOperandTypes()));
}

/// Builds the replacement operations of one rewrite: generic ONNX
/// operations, and constants shared per function and value at the start of
/// the function.
class ONNXBuilder {
public:
  ONNXBuilder(mlir::OpBuilder &builder, mlir::Location location,
              llvm::DenseMap<mlir::Attribute, mlir::Value> &constants)
      : builder(builder), location(location), constants(constants) {}

  mlir::OpBuilder &builder;
  mlir::Location location;

  mlir::Value constant(mlir::DenseElementsAttr value) {
    mlir::Value &cached = constants[value];
    if (!cached) {
      mlir::OpBuilder::InsertionGuard guard(builder);
      mlir::Operation *function = builder.getInsertionBlock()->getParentOp();
      while (!mlir::isa<mlir::func::FuncOp>(function))
        function = function->getParentOp();
      builder.setInsertionPointToStart(
          &mlir::cast<mlir::func::FuncOp>(function).getBody().front());
      cached = mlir::arith::ConstantOp::create(builder, location, value);
    }
    return cached;
  }

  /// A 1-D i64 constant (shape, axes, starts, ...).
  mlir::Value integers(llvm::ArrayRef<int64_t> values) {
    auto type = mlir::RankedTensorType::get(
        {static_cast<int64_t>(values.size())}, builder.getI64Type());
    return constant(mlir::DenseIntElementsAttr::get(type, values));
  }

  /// A one-element f32 constant of shape [1].
  mlir::Value scalar(float value) {
    auto type = mlir::RankedTensorType::get({1}, builder.getF32Type());
    return constant(mlir::DenseElementsAttr::get(type, value));
  }

  mlir::Value create(llvm::StringRef name, mlir::ValueRange operands,
                     mlir::Type result,
                     llvm::ArrayRef<mlir::NamedAttribute> attributes = {}) {
    mlir::OperationState state(location, name);
    state.addOperands(operands);
    state.addTypes(result);
    state.addAttributes(attributes);
    return builder.create(state)->getResult(0);
  }

  /// An si64 attribute, as ONNX integer attributes are typed.
  mlir::IntegerAttr signedInteger(int64_t value) {
    return builder.getIntegerAttr(builder.getIntegerType(64, /*isSigned=*/true),
                                  value);
  }

  /// data[..., start:end:1, ...] along `axis`.
  mlir::Value slice(mlir::Value data, int64_t axis, int64_t start, int64_t end,
                    mlir::Type result) {
    return create("onnx.Slice",
                  {data, integers({start}), integers({end}), integers({axis}),
                   integers({1})},
                  result);
  }

  mlir::Value reshape(mlir::Value data, llvm::ArrayRef<int64_t> shape,
                      mlir::RankedTensorType result) {
    return create("onnx.Reshape", {data, integers(shape)}, result,
                  {builder.getNamedAttr("allowzero", signedInteger(0))});
  }

  mlir::Value transpose(mlir::Value data, llvm::ArrayRef<int64_t> permutation,
                        mlir::RankedTensorType result) {
    return create(
        "onnx.Transpose", {data}, result,
        {builder.getNamedAttr("perm", builder.getI64ArrayAttr(permutation))});
  }

private:
  llvm::DenseMap<mlir::Attribute, mlir::Value> &constants;
};
} // namespace vrc::onnx_rewrite

#endif
