#ifndef VRC_CONVERSION_LLVMTOHIGHLEVEL_LINKHOSTLIBRARIES_H
#define VRC_CONVERSION_LLVMTOHIGHLEVEL_LINKHOSTLIBRARIES_H
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include <string>

namespace vrc {

// A Host library module and the name diagnostics use for it, normally the
// file it was loaded from. The linker only reads the module.
struct HostLibrary {
  std::string name;
  mlir::ModuleOp module;
};

// Archive linking of Host libraries into `program`, independent of the
// dialect the symbols use (LLVM, func, UdonHL, ...):
//
// - Every symbol of the program is kept. The program references (found with
//   SymbolTable::getSymbolUses) that it only declares or does not have are
//   resolved from the public definitions of the libraries. The references of
//   every pulled definition are resolved the same way, from the program
//   first, so a program definition wins over a library definition.
// - Two libraries that publicly define a needed symbol are an error.
// - A program declaration replaced by a library definition must have the
//   same type; it is erased and the definition takes its place.
// - Library statics (internal/private) bind only to references from their
//   own library. A pulled static whose name is already taken is renamed.
// - Every pulled definition becomes internal (LLVM linkage) or private
//   (symbol visibility). A library declaration that nothing defines is
//   copied unchanged so that pulled code stays valid.
// - Unresolved references are not an error; later passes report the ones
//   that matter. Library module attributes and unused library definitions
//   are never copied.
mlir::LogicalResult linkHostLibraries(mlir::ModuleOp program,
                                      llvm::ArrayRef<HostLibrary> libraries);

// Loads a Host library module from textual MLIR or MLIR bytecode. Emits an
// error and returns null on failure.
mlir::OwningOpRef<mlir::ModuleOp> loadHostLibrary(llvm::StringRef path,
                                                  mlir::MLIRContext *context);

} // namespace vrc

#endif // VRC_CONVERSION_LLVMTOHIGHLEVEL_LINKHOSTLIBRARIES_H
