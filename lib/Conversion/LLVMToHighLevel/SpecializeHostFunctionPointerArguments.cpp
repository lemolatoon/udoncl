// A UDONCL_NOINLINE function keeps one Udon body, so a function pointer it
// takes is a dispatched id there. A call that passes the address of a
// function instead calls a clone of the callee for that address, whose
// indirect calls then have a known callee (function specialization), as
// `qsort(a, n, size, compare)` needs to compare without a dispatch.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_SPECIALIZEHOSTFUNCTIONPOINTERARGUMENTSPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

struct SpecializeHostFunctionPointerArgumentsPass
    : impl::SpecializeHostFunctionPointerArgumentsPassBase<
          SpecializeHostFunctionPointerArgumentsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable symbols(module);
    OpBuilder builder(&getContext());
    // The clone of each callee for each list of (parameter, function).
    std::map<
        std::pair<Operation *, std::vector<std::pair<unsigned, Operation *>>>,
        LLVM::LLVMFuncOp>
        clones;
    std::function<void(LLVM::LLVMFuncOp)> specializeCalls;
    auto specialize = [&](LLVM::CallOp call) {
      std::optional<StringRef> name = call.getCallee();
      auto callee =
          name ? symbols.lookup<LLVM::LLVMFuncOp>(*name) : LLVM::LLVMFuncOp();
      if (!callee || callee.isExternal() || callee.isVarArg() ||
          !callee->hasAttr("vrc.no_inline"))
        return;
      std::vector<std::pair<unsigned, Operation *>> constants;
      for (auto [index, argument] : llvm::enumerate(call.getArgOperands()))
        if (auto address = argument.getDefiningOp<LLVM::AddressOfOp>())
          if (auto function =
                  symbols.lookup<LLVM::LLVMFuncOp>(address.getGlobalName()))
            constants.push_back({static_cast<unsigned>(index), function});
      if (constants.empty())
        return;
      LLVM::LLVMFuncOp &clone = clones[{callee, constants}];
      if (!clone) {
        clone = callee.clone();
        std::string cloneName = callee.getSymName().str();
        for (auto [index, function] : constants)
          cloneName +=
              "__" + cast<LLVM::LLVMFuncOp>(function).getSymName().str();
        clone.setSymName(cloneName);
        clone.setLinkage(LLVM::Linkage::Internal);
        symbols.insert(clone, module.getBody()->end());
        Block &entry = clone.getBody().front();
        builder.setInsertionPointToStart(&entry);
        llvm::BitVector erased(clone.getNumArguments());
        for (auto [index, function] : constants) {
          BlockArgument parameter = entry.getArgument(index);
          parameter.replaceAllUsesWith(LLVM::AddressOfOp::create(
              builder, clone.getLoc(), parameter.getType(),
              cast<LLVM::LLVMFuncOp>(function).getSymName()));
          erased.set(index);
        }
        if (failed(clone.eraseArguments(erased))) {
          clone.emitError("cannot specialize the function pointer "
                          "parameters");
          return signalPassFailure();
        }
        specializeCalls(clone);
      }
      SmallVector<Value> arguments;
      for (auto [index, argument] : llvm::enumerate(call.getArgOperands()))
        if (!llvm::is_contained(llvm::make_first_range(constants), index))
          arguments.push_back(argument);
      builder.setInsertionPoint(call);
      auto replacement =
          LLVM::CallOp::create(builder, call.getLoc(), clone, arguments);
      call.replaceAllUsesWith(replacement.getResults());
      llvm::SmallSetVector<Operation *, 4> addresses;
      for (Value argument : call.getArgOperands())
        if (auto address = argument.getDefiningOp<LLVM::AddressOfOp>())
          addresses.insert(address);
      call.erase();
      for (Operation *address : addresses)
        if (address->use_empty())
          address->erase();
    };
    specializeCalls = [&](LLVM::LLVMFuncOp function) {
      SmallVector<LLVM::CallOp> calls;
      function.walk([&](LLVM::CallOp call) { calls.push_back(call); });
      for (LLVM::CallOp call : calls)
        specialize(call);
    };
    SmallVector<LLVM::LLVMFuncOp> functions(module.getOps<LLVM::LLVMFuncOp>());
    for (LLVM::LLVMFuncOp function : functions)
      specializeCalls(function);
  }
};

} // namespace
} // namespace vrc
