// The ONNX models of a Host: the ONNX binding metadata of a Host of one
// model (`udoncl.onnx_binding`), or of the Hosts of several models linked
// into one by vrc-link-onnx-hosts (`udoncl.onnx_bindings`, model k being
// entry k, its definitions renamed with the suffix `__<model name>`).
#ifndef VRC_CONVERSION_VRCTOUDONHL_ONNXMODELS_H
#define VRC_CONVERSION_VRCTOUDONHL_ONNXMODELS_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/SmallVector.h"
#include <string>

namespace vrc {

struct ONNXModels {
  /// The binding of each model, in the order of their model indices.
  llvm::SmallVector<mlir::DictionaryAttr> bindings;
  /// The Host links several models.
  bool linked = false;

  bool empty() const { return bindings.empty(); }

  /// The suffix of the definitions of the model of `binding`: none for a
  /// Host of one model.
  std::string suffix(mlir::DictionaryAttr binding) const {
    if (!linked)
      return "";
    auto name = binding.getAs<mlir::StringAttr>("model_name");
    return ("__" + name.getValue()).str();
  }

  /// `"a", "b"`: the names of the models, for diagnostics.
  std::string names() const {
    std::string text;
    for (mlir::DictionaryAttr binding : bindings)
      if (auto name = binding.getAs<mlir::StringAttr>("model_name"))
        text += (text.empty() ? "\"" : ", \"") + name.getValue().str() + "\"";
    return text;
  }
};

/// The ONNX models of `module`; none without ONNX binding metadata. The
/// linked bindings must each name their model and be indexed by their
/// position.
inline mlir::FailureOr<ONNXModels> getONNXModels(mlir::ModuleOp module) {
  ONNXModels models;
  auto one = module->getAttrOfType<mlir::DictionaryAttr>("udoncl.onnx_binding");
  mlir::Attribute many = module->getAttr("udoncl.onnx_bindings");
  if (one && many)
    return module.emitError("an ONNX Host has both udoncl.onnx_binding and "
                            "udoncl.onnx_bindings");
  if (one) {
    models.bindings.push_back(one);
    return models;
  }
  if (!many)
    return models;
  auto array = llvm::dyn_cast<mlir::ArrayAttr>(many);
  if (!array || array.empty())
    return module.emitError(
        "udoncl.onnx_bindings is not an array of ONNX bindings");
  for (auto [position, attribute] : llvm::enumerate(array)) {
    auto binding = llvm::dyn_cast<mlir::DictionaryAttr>(attribute);
    auto index = binding ? binding.getAs<mlir::IntegerAttr>("model_index")
                         : mlir::IntegerAttr();
    auto name = binding ? binding.getAs<mlir::StringAttr>("model_name")
                        : mlir::StringAttr();
    if (!index || !name || index.getInt() != static_cast<int64_t>(position))
      return module.emitError()
             << "linked ONNX binding " << position
             << " does not name its model with model index " << position;
    models.bindings.push_back(binding);
  }
  models.linked = true;
  return models;
}

} // namespace vrc

#endif // VRC_CONVERSION_VRCTOUDONHL_ONNXMODELS_H
