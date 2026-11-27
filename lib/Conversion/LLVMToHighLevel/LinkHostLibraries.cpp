#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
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

/// How a recovered symbol links, from the LLVM linkage it was recovered
/// from. Recovery accepts only external, internal and private linkage (weak
/// and linkonce symbols fail it), so there is nothing else to resolve.
enum class Linkage {
  /// Internal or private: only its own module refers to it, by name.
  Local,
  /// A function or global declaration: resolved by name.
  Declaration,
  /// An external definition: resolves the declarations of its name.
  External,
};

Linkage linkageOf(Operation *operation) {
  // A recovered C global carries its LLVM linkage: private and internal both
  // recover as "internal", and an "external" global has no initializer.
  if (auto global = dyn_cast<udonhl::GlobalOp>(operation))
    return global.getLinkage() == "internal" ? Linkage::Local
                                             : Linkage::Declaration;
  // A function of internal or private linkage recovers as a private
  // definition, an external one as a public definition, and a declaration
  // as a private declaration; a memref.global is a private definition.
  auto symbol = cast<SymbolOpInterface>(operation);
  if (symbol.isDeclaration())
    return Linkage::Declaration;
  return symbol.isPrivate() ? Linkage::Local : Linkage::External;
}

/// Merges the recovered Host library `library`, nested in `destination`, into
/// it and erases it, as the LLVM linker does: only symbols of external
/// linkage resolve by name, and a local symbol of either module that shares
/// a name with a symbol of the other is renamed, the library's own first.
LogicalResult linkLibrary(ModuleOp destination, ModuleOp library) {
  for (NamedAttribute attribute : library->getAttrs())
    if (attribute.getName() != libraryAttribute &&
        !destination->hasAttr(attribute.getName()))
      destination->setAttr(attribute.getName(), attribute.getValue());

  SymbolTable symbols(destination);
  SymbolTable librarySymbols(library);
  // Rename every colliding local symbol before anything moves, so each
  // module's references still name its own symbols: a library local takes
  // a name neither module has, and so does a Host local that a library
  // declaration or external definition shares its name with.
  for (Operation &operation : library.getBody()->getOperations()) {
    auto symbol = dyn_cast<SymbolOpInterface>(&operation);
    if (!symbol)
      continue;
    Operation *existing = symbols.lookup(symbol.getName());
    if (!existing)
      continue;
    FailureOr<StringAttr> renamed =
        linkageOf(&operation) == Linkage::Local
            ? librarySymbols.renameToUnique(&operation, {&symbols})
        : linkageOf(existing) == Linkage::Local
            ? symbols.renameToUnique(existing, {&librarySymbols})
            : FailureOr<StringAttr>(StringAttr());
    if (failed(renamed))
      return operation.emitError("cannot rename Host library symbol ")
             << symbol.getName();
  }

  for (Operation &operation :
       llvm::make_early_inc_range(library.getBody()->getOperations())) {
    auto symbol = dyn_cast<SymbolOpInterface>(&operation);
    if (!symbol) {
      operation.moveBefore(destination.getBody(), destination.getBody()->end());
      continue;
    }
    // Only a declaration or an external definition of either side is left
    // under a shared name: a library function replaces the Host's
    // declaration of it, an external definition in both modules fails, as
    // in the LLVM linker, and any other library symbol is dropped for the
    // Host's.
    if (Operation *existing = symbols.lookup(symbol.getName())) {
      auto existingFunction = dyn_cast<func::FuncOp>(existing);
      auto libraryFunction = dyn_cast<func::FuncOp>(&operation);
      if (linkageOf(&operation) == Linkage::External &&
          linkageOf(existing) == Linkage::External)
        return operation.emitError("Host library redefines ")
               << symbol.getName() << ", which the Host defines";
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
