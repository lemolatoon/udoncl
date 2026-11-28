// The functions whose addresses each pointer value of a linked Host program
// may hold: a flow-insensitive, interprocedural analysis on the LLVM dialect
// that vrc-lower-host-function-pointers uses to narrow the candidates of an
// indirect call.

#ifndef VRC_LIB_CONVERSION_LLVMTOHIGHLEVEL_FUNCTIONPOINTERFLOW_H
#define VRC_LIB_CONVERSION_LLVMTOHIGHLEVEL_FUNCTIONPOINTERFLOW_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>
#include <utility>

namespace vrc {

/// The address-taken functions (by index) a value may hold, and whether it
/// may hold any function because its origin is not followed.
struct FunctionSources {
  llvm::BitVector functions;
  bool unknown = false;

  bool empty() const { return !unknown && functions.none(); }
  /// Adds `other`; returns whether anything was new.
  bool merge(const FunctionSources &other);
};

/// A memory location a pointer is loaded from or stored to: the object (a
/// global or an alloca; null when the base pointer has an unknown origin)
/// with the byte offset into it (none when an index is dynamic), and the
/// field identity of Clang's struct-path TBAA: the (structure, offset) pairs
/// of the access, its base structure and those nested at its offset. A
/// location without fields may be any field.
struct FunctionPointerLocation {
  mlir::Operation *root = nullptr;
  /// The root is an alloca whose address does not escape: only accesses
  /// through its own address reach it.
  bool privateRoot = false;
  std::optional<int64_t> offset;
  bool anyField = true;
  llvm::SmallVector<std::pair<mlir::StringAttr, int64_t>, 2> fields;

  bool operator==(const FunctionPointerLocation &other) const;
  /// Two objects never alias, nor a private object and an access through
  /// a pointer of unknown origin; otherwise the fields must agree.
  bool mayAlias(const FunctionPointerLocation &other) const;
};

class FunctionPointerFlow {
public:
  /// `functions` are the address-taken functions; a function pointer value
  /// holds one of them, by index.
  FunctionPointerFlow(mlir::ModuleOp module, mlir::SymbolTable &symbols,
                      llvm::ArrayRef<mlir::LLVM::LLVMFuncOp> functions);

  /// Propagates to a fixed point.
  void run();

  /// The functions `callee` may hold that have exactly `type`, in the order
  /// of the address-taken functions: every function of `type` when the
  /// callee's origin is not followed.
  llvm::SmallVector<mlir::LLVM::LLVMFuncOp>
  candidates(mlir::Value callee, mlir::LLVM::LLVMFunctionType type);

private:
  FunctionSources none();
  FunctionSources sourcesOf(mlir::Value value);
  bool flow(mlir::Value to, const FunctionSources &from);
  bool store(const FunctionPointerLocation &location,
             const FunctionSources &from);
  FunctionSources load(const FunctionPointerLocation &location);
  FunctionPointerLocation locate(mlir::Value address, mlir::ArrayAttr tags);
  llvm::SmallVector<mlir::LLVM::LLVMFuncOp>
  candidates(const FunctionSources &sources, mlir::LLVM::LLVMFunctionType type);
  /// Fills the fields of the initializer entry at `offset` of a global of
  /// `type`.
  void initializerFields(mlir::Type type, int64_t offset,
                         FunctionPointerLocation &location);
  void readInitializers();
  bool transfer(mlir::Operation *op);

  mlir::ModuleOp module;
  mlir::SymbolTable &symbols;
  mlir::DataLayout layout;
  llvm::SmallVector<mlir::LLVM::LLVMFuncOp> functions;
  llvm::DenseMap<mlir::Operation *, unsigned> indices;
  llvm::DenseMap<mlir::Value, FunctionSources> values;
  llvm::DenseMap<mlir::Operation *, FunctionSources> returns;
  llvm::SmallVector<std::pair<FunctionPointerLocation, FunctionSources>> memory;
  /// The allocas whose addresses do not escape.
  llvm::DenseSet<mlir::Operation *> privateAllocas;
  /// The TBAA structure type descriptors of the module, by name.
  llvm::DenseMap<mlir::StringAttr,
                 llvm::SmallVector<mlir::LLVM::TBAATypeDescriptorAttr, 1>>
      structures;
};

} // namespace vrc

#endif // VRC_LIB_CONVERSION_LLVMTOHIGHLEVEL_FUNCTIONPOINTERFLOW_H
