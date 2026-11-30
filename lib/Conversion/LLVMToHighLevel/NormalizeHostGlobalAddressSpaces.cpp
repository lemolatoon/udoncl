// Move the static allocation bodies of LLVM's GlobalOpt to address space 0.
//
// GlobalOpt replaces a constant-size allocation that is stored to one global,
// and only reached through it, with a static `.body` global: `static int *p;
// if (!p) p = malloc(64);` becomes `@p.body` and a `@p.init` flag. It creates
// the body in the default global address space of the data layout, which is
// 1 for SPIR, while every C global of the Host is in address space 0, the raw
// heap's. The body is an ordinary C object, so it moves to address space 0
// with every address computed from it (docs/architecture/host-typed-heaps.md,
// stage 6).
#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_NORMALIZEHOSTGLOBALADDRESSSPACESPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

/// A constant pointer that names no object: rebuilt in address space 0.
bool isNullish(Value value) {
  return isa_and_nonnull<LLVM::ZeroOp, LLVM::UndefOp, LLVM::PoisonOp>(
      value.getDefiningOp());
}

/// The addresses computed from one global, and what moving them to address
/// space 0 also changes.
struct Move {
  llvm::SetVector<Value> addresses;
  /// Operands that combine an address with a null, undef or poison constant.
  SmallVector<OpOperand *> constants;
  SmallVector<LLVM::AddrSpaceCastOp> casts;
};

/// Every address of `global`, or failure when one reaches an operation that
/// needs it in its own address space.
FailureOr<Move> collect(ModuleOp module, LLVM::GlobalOp global) {
  Move move;
  auto uses = SymbolTable::getSymbolUses(global, module);
  if (!uses)
    return failure();
  for (const SymbolTable::SymbolUse &use : *uses) {
    auto address = dyn_cast<LLVM::AddressOfOp>(use.getUser());
    if (!address || !address->getParentOfType<LLVM::LLVMFuncOp>())
      return failure();
    move.addresses.insert(address.getResult());
  }
  Type type =
      LLVM::LLVMPointerType::get(module.getContext(), global.getAddrSpace());
  // An operand that may be another pointer than an address of the global.
  SmallVector<OpOperand *> mixed;
  for (unsigned next = 0; next < move.addresses.size(); ++next) {
    Value address = move.addresses[next];
    if (address.getType() != type)
      return failure();
    for (OpOperand &use : address.getUses()) {
      Operation *user = use.getOwner();
      if (auto offset = dyn_cast<LLVM::GEPOp>(user)) {
        if (use.get() != offset.getBase())
          return failure();
        move.addresses.insert(offset.getResult());
      } else if (isa<LLVM::LoadOp, LLVM::StoreOp, LLVM::MemsetOp,
                     LLVM::MemsetInlineOp, LLVM::MemcpyOp, LLVM::MemcpyInlineOp,
                     LLVM::MemmoveOp, LLVM::PtrToIntOp>(user)) {
        continue;
      } else if (auto compare = dyn_cast<LLVM::ICmpOp>(user)) {
        for (OpOperand &operand : compare->getOpOperands())
          mixed.push_back(&operand);
      } else if (auto select = dyn_cast<LLVM::SelectOp>(user)) {
        if (use.get() == select.getCondition())
          return failure();
        mixed.push_back(&select.getTrueValueMutable());
        mixed.push_back(&select.getFalseValueMutable());
        move.addresses.insert(select.getResult());
      } else if (auto cast = dyn_cast<LLVM::AddrSpaceCastOp>(user)) {
        auto result = dyn_cast<LLVM::LLVMPointerType>(cast.getType());
        if (!result || result.getAddressSpace() != 0)
          return failure();
        move.casts.push_back(cast);
      } else if (auto branch = dyn_cast<BranchOpInterface>(user)) {
        std::optional<BlockArgument> argument =
            branch.getSuccessorBlockArgument(use.getOperandNumber());
        if (!argument)
          return failure();
        move.addresses.insert(*argument);
      } else {
        return failure();
      }
    }
  }
  // Every value a block argument of the addresses receives.
  for (Value address : move.addresses) {
    auto argument = dyn_cast<BlockArgument>(address);
    if (!argument)
      continue;
    Block *block = argument.getOwner();
    for (Block *predecessor : block->getPredecessors()) {
      auto branch = dyn_cast<BranchOpInterface>(predecessor->getTerminator());
      if (!branch)
        return failure();
      for (unsigned successor = 0; successor < branch->getNumSuccessors();
           ++successor) {
        if (branch->getSuccessor(successor) != block)
          continue;
        SuccessorOperands operands = branch.getSuccessorOperands(successor);
        unsigned index = argument.getArgNumber();
        if (index < operands.getProducedOperandCount())
          return failure();
        mixed.push_back(&operands.getMutableForwardedOperands()
                             [index - operands.getProducedOperandCount()]);
      }
    }
  }
  for (OpOperand *operand : mixed) {
    if (move.addresses.contains(operand->get()))
      continue;
    if (!isNullish(operand->get()))
      return failure();
    move.constants.push_back(operand);
  }
  return move;
}

struct NormalizeHostGlobalAddressSpacesPass
    : impl::NormalizeHostGlobalAddressSpacesPassBase<
          NormalizeHostGlobalAddressSpacesPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    Type flat = LLVM::LLVMPointerType::get(&getContext(), 0);
    SmallVector<LLVM::GlobalOp> globals;
    for (LLVM::GlobalOp global : module.getOps<LLVM::GlobalOp>())
      if (global.getAddrSpace() != 0 &&
          (global.getLinkage() == LLVM::Linkage::Internal ||
           global.getLinkage() == LLVM::Linkage::Private) &&
          global.getSection().value_or("") != "llvm.metadata")
        globals.push_back(global);
    OpBuilder builder(&getContext());
    for (LLVM::GlobalOp global : globals) {
      FailureOr<Move> move = collect(module, global);
      if (failed(move))
        continue;
      global.setAddrSpace(0);
      for (Value address : move->addresses)
        address.setType(flat);
      for (OpOperand *operand : move->constants) {
        Operation *constant = operand->get().getDefiningOp();
        builder.setInsertionPoint(constant);
        Operation *rebuilt = builder.clone(*constant);
        rebuilt->getResult(0).setType(flat);
        operand->set(rebuilt->getResult(0));
        if (constant->use_empty())
          constant->erase();
      }
      for (LLVM::AddrSpaceCastOp cast : move->casts) {
        cast.getResult().replaceAllUsesWith(cast.getArg());
        cast.erase();
      }
    }
  }
};

} // namespace
} // namespace vrc
