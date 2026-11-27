#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_LINKHOSTLIBRARIESPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

constexpr StringLiteral libraryAttribute = "udoncl.host_library";

/// Merges the recovered Host library `library`, nested in `destination`, into
/// it and erases it.
LogicalResult linkLibrary(ModuleOp destination, ModuleOp library) {
  for (NamedAttribute attribute : library->getAttrs())
    if (attribute.getName() != libraryAttribute &&
        !destination->hasAttr(attribute.getName()))
      destination->setAttr(attribute.getName(), attribute.getValue());

  SymbolTable symbols(destination);
  for (Operation &operation :
       llvm::make_early_inc_range(library.getBody()->getOperations())) {
    auto symbol = dyn_cast<SymbolOpInterface>(&operation);
    if (!symbol) {
      operation.moveBefore(destination.getBody(), destination.getBody()->end());
      continue;
    }
    Operation *existing = symbols.lookup(symbol.getName());
    if (existing) {
      auto existingFunction = dyn_cast<func::FuncOp>(existing);
      auto libraryFunction = dyn_cast<func::FuncOp>(&operation);
      if (existingFunction && libraryFunction &&
          existingFunction.isDeclaration()) {
        if (existingFunction.getFunctionType() !=
            libraryFunction.getFunctionType())
          return existingFunction.emitError(
                     "Host library definition has a mismatched ABI for ")
                 << symbol.getName() << ": expected "
                 << existingFunction.getFunctionType() << ", recovered "
                 << libraryFunction.getFunctionType();
        symbols.erase(existingFunction);
      } else {
        operation.erase();
        continue;
      }
    }
    operation.moveBefore(destination.getBody(), destination.getBody()->end());
    symbols.insert(&operation);
  }
  library.erase();
  return success();
}

struct LinkHostLibrariesPass
    : impl::LinkHostLibrariesPassBase<LinkHostLibrariesPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<ModuleOp> libraries;
    for (ModuleOp library : module.getOps<ModuleOp>())
      if (library->hasAttr(libraryAttribute))
        libraries.push_back(library);
    for (ModuleOp library : libraries)
      if (failed(linkLibrary(module, library)))
        return signalPassFailure();
  }
};

} // namespace
} // namespace vrc
