// A Host C function pointer is a dense integer id: 0 is NULL, and every
// function whose address the whole linked program takes gets a unique id
// from 1. This pass assigns the ids on the LLVM dialect of the linked Host
// program, replaces each function address with `inttoptr` of its id (also in
// global initializers, which then hold plain data), and turns every indirect
// call into a direct call of a dispatcher of its signature: a switch on the
// id with a direct call of each candidate. The dispatchers hold only direct
// calls, so the inliner, SCCP, the recursion and bank checks and the
// may-suspend propagation of the later pipeline work on them unchanged.

#include "FunctionPointerFlow.h"
#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <string>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_LOWERHOSTFUNCTIONPOINTERSPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

/// Whether every use of a function address is the callee of a call, which
/// becomes a direct call: the function then needs no id.
bool onlyCalled(LLVM::AddressOfOp address) {
  return llvm::all_of(address->getUses(), [](OpOperand &use) {
    auto call = dyn_cast<LLVM::CallOp>(use.getOwner());
    return call && !call.getCallee() && use.getOperandNumber() == 0;
  });
}

/// Whether an operation is inside the initializer of an LLVM metadata
/// global (`llvm.used`, `llvm.global.annotations`, ...), whose function
/// addresses are not Host function pointers.
bool inMetadataGlobal(Operation *op) {
  auto global = op->getParentOfType<LLVM::GlobalOp>();
  if (!global)
    return false;
  if (global.getSymName().starts_with("llvm."))
    return true;
  std::optional<StringRef> section = global.getSection();
  return section && *section == "llvm.metadata";
}

/// A zero of a call result type: the value of a call that is undefined
/// behavior.
Value zeroValue(OpBuilder &builder, Location loc, Type type) {
  if (auto integer = dyn_cast<IntegerType>(type))
    return LLVM::ConstantOp::create(builder, loc, type,
                                    builder.getIntegerAttr(integer, 0));
  if (auto floating = dyn_cast<FloatType>(type))
    return LLVM::ConstantOp::create(builder, loc, type,
                                    builder.getFloatAttr(floating, 0.0));
  return LLVM::ZeroOp::create(builder, loc, type);
}

/// An indirect call and the functions it may call.
struct IndirectCall {
  LLVM::CallOp call;
  SmallVector<LLVM::LLVMFuncOp> candidates;
};

/// A dispatcher of one signature and candidate set.
struct Dispatcher {
  LLVM::LLVMFunctionType type;
  SmallVector<LLVM::LLVMFuncOp> candidates;
  LLVM::LLVMFuncOp function;
};

struct LowerHostFunctionPointersPass
    : impl::LowerHostFunctionPointersPassBase<LowerHostFunctionPointersPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable symbols(module);
    auto addressed = [&](LLVM::AddressOfOp address) {
      return symbols.lookup<LLVM::LLVMFuncOp>(address.getGlobalName());
    };
    SmallVector<LLVM::CallOp> calls;
    SmallVector<LLVM::AddressOfOp> addresses;
    bool invalid = false;
    module.walk([&](Operation *op) {
      if (auto call = dyn_cast<LLVM::CallOp>(op)) {
        if (call.getCallee())
          return;
        if (call.getVarCalleeType()) {
          call.emitError("indirect calls of variadic Host functions are not "
                         "supported");
          invalid = true;
          return;
        }
        calls.push_back(call);
      } else if (auto address = dyn_cast<LLVM::AddressOfOp>(op)) {
        if (addressed(address) && !inMetadataGlobal(address))
          addresses.push_back(address);
      }
    });
    if (invalid)
      return signalPassFailure();
    if (calls.empty() && addresses.empty())
      return;

    // The address-taken functions, which indirect calls may reach.
    llvm::SetVector<Operation *> taken;
    for (LLVM::AddressOfOp address : addresses)
      if (!onlyCalled(address))
        taken.insert(addressed(address));
    SmallVector<LLVM::LLVMFuncOp> functions, takenFunctions;
    for (auto function : module.getOps<LLVM::LLVMFuncOp>()) {
      functions.push_back(function);
      if (taken.contains(function))
        takenFunctions.push_back(function);
    }
    FunctionPointerFlow flow(module, symbols, takenFunctions);
    flow.run();

    SmallVector<IndirectCall> indirect;
    for (LLVM::CallOp call : calls) {
      LLVM::LLVMFunctionType type = call.getCalleeFunctionType();
      IndirectCall entry{call, {}};
      auto address = call.getOperand(0).getDefiningOp<LLVM::AddressOfOp>();
      if (LLVM::LLVMFuncOp function = address ? addressed(address) : nullptr) {
        if (function.getFunctionType() != type) {
          call.emitError() << "calls '" << function.getSymName()
                           << "' through a pointer with the signature " << type
                           << ", but '" << function.getSymName()
                           << "' has the signature "
                           << function.getFunctionType();
          invalid = true;
          continue;
        }
        entry.candidates.push_back(function);
      } else {
        entry.candidates = flow.candidates(call.getOperand(0), type);
      }
      indirect.push_back(std::move(entry));
    }
    if (invalid)
      return signalPassFailure();

    OpBuilder builder(&getContext());
    Type i32 = builder.getI32Type();
    SmallVector<Dispatcher> dispatchers;
    auto dispatcherOf = [&](LLVM::LLVMFunctionType type,
                            ArrayRef<LLVM::LLVMFuncOp> candidates) {
      for (Dispatcher &dispatcher : dispatchers)
        if (dispatcher.type == type &&
            ArrayRef<LLVM::LLVMFuncOp>(dispatcher.candidates) == candidates)
          return dispatcher.function;
      SmallVector<Type> parameters{i32};
      llvm::append_range(parameters, type.getParams());
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToEnd(module.getBody());
      auto function = LLVM::LLVMFuncOp::create(
          builder, module.getLoc(),
          "__udoncl_indirect_call_" + std::to_string(dispatchers.size()),
          LLVM::LLVMFunctionType::get(type.getReturnType(), parameters),
          LLVM::Linkage::Internal);
      function->setAttr("vrc.indirect_call_dispatch", builder.getUnitAttr());
      symbols.insert(function);
      dispatchers.push_back(
          {type, SmallVector<LLVM::LLVMFuncOp>(candidates), function});
      return function;
    };

    // The calls that replace the indirect calls, and their candidates.
    SmallVector<IndirectCall> sites;
    for (IndirectCall &entry : indirect) {
      LLVM::CallOp call = entry.call;
      Location loc = call.getLoc();
      builder.setInsertionPoint(call);
      if (entry.candidates.empty()) {
        // Undefined behavior: no function can be called.
        for (Value result : call.getResults())
          result.replaceAllUsesWith(zeroValue(builder, loc, result.getType()));
        call.erase();
        continue;
      }
      LLVM::CallOp direct;
      if (entry.candidates.size() == 1) {
        direct = LLVM::CallOp::create(builder, loc, entry.candidates.front(),
                                      call.getArgOperands());
      } else {
        LLVM::LLVMFuncOp dispatcher =
            dispatcherOf(call.getCalleeFunctionType(), entry.candidates);
        SmallVector<Value> arguments{
            LLVM::PtrToIntOp::create(builder, loc, i32, call.getOperand(0))};
        llvm::append_range(arguments, call.getArgOperands());
        direct = LLVM::CallOp::create(builder, loc, dispatcher, arguments);
      }
      call.replaceAllUsesWith(direct.getResults());
      call.erase();
      sites.push_back({direct, entry.candidates});
    }

    // Ids for the functions whose address remains, and for the candidates
    // of the dispatchers, in module order.
    llvm::SetVector<Operation *> identified;
    SmallVector<LLVM::AddressOfOp> remaining;
    for (LLVM::AddressOfOp address : addresses) {
      if (address->use_empty()) {
        address.erase();
        continue;
      }
      remaining.push_back(address);
      identified.insert(addressed(address));
    }
    for (Dispatcher &dispatcher : dispatchers)
      for (LLVM::LLVMFuncOp candidate : dispatcher.candidates)
        identified.insert(candidate);
    llvm::DenseMap<Operation *, int32_t> ids;
    for (LLVM::LLVMFuncOp function : functions) {
      if (!identified.contains(function))
        continue;
      int32_t id = static_cast<int32_t>(ids.size()) + 1;
      ids[function] = id;
      function->setAttr("vrc.function_id", builder.getI32IntegerAttr(id));
    }

    for (LLVM::AddressOfOp address : remaining) {
      builder.setInsertionPoint(address);
      Value id = LLVM::ConstantOp::create(
          builder, address.getLoc(), i32,
          builder.getI32IntegerAttr(ids.lookup(addressed(address))));
      address.replaceAllUsesWith(LLVM::IntToPtrOp::create(builder,
                                                          address.getLoc(),
                                                          address.getType(), id)
                                     .getResult());
      address.erase();
    }

    for (Dispatcher &dispatcher : dispatchers) {
      LLVM::LLVMFuncOp function = dispatcher.function;
      Location loc = function.getLoc();
      Block *entry = function.addEntryBlock(builder);
      Value id = entry->getArgument(0);
      ValueRange arguments = entry->getArguments().drop_front();
      SmallVector<APInt> values;
      SmallVector<Block *> destinations;
      for (LLVM::LLVMFuncOp candidate : dispatcher.candidates) {
        Block *block =
            builder.createBlock(&function.getBody(), function.getBody().end());
        auto call = LLVM::CallOp::create(builder, loc, candidate, arguments);
        LLVM::ReturnOp::create(builder, loc, call.getResults());
        values.push_back(APInt(32, ids.lookup(candidate)));
        destinations.push_back(block);
      }
      Block *unreachable =
          builder.createBlock(&function.getBody(), function.getBody().end());
      LLVM::UnreachableOp::create(builder, loc);
      builder.setInsertionPointToEnd(entry);
      SmallVector<ValueRange> operands(destinations.size(), ValueRange());
      LLVM::SwitchOp::create(builder, loc, id, unreachable, ValueRange(),
                             values, destinations, operands);
    }

    if (failed(rejectRecursion(module, symbols, sites)))
      return signalPassFailure();
  }

  /// Rejects an indirect call that a candidate calls back: the Host has no
  /// recursion. The cycle is named without the dispatchers.
  static LogicalResult rejectRecursion(ModuleOp module, SymbolTable &symbols,
                                       MutableArrayRef<IndirectCall> sites) {
    llvm::DenseMap<Operation *, SmallVector<Operation *>> callees;
    module.walk([&](LLVM::CallOp call) {
      if (std::optional<StringRef> callee = call.getCallee())
        if (auto function = symbols.lookup<LLVM::LLVMFuncOp>(*callee))
          callees[call->getParentOfType<LLVM::LLVMFuncOp>()].push_back(
              function);
    });
    bool recursive = false;
    for (IndirectCall &site : sites) {
      Operation *caller = site.call->getParentOfType<LLVM::LLVMFuncOp>();
      for (LLVM::LLVMFuncOp candidate : site.candidates) {
        // The shortest path of calls from the candidate back to the caller.
        llvm::DenseMap<Operation *, Operation *> parents{{candidate, nullptr}};
        SmallVector<Operation *> queue{candidate};
        for (size_t next = 0; next < queue.size() && !parents.count(caller);
             ++next)
          for (Operation *callee : callees.lookup(queue[next]))
            if (parents.try_emplace(callee, queue[next]).second)
              queue.push_back(callee);
        if (!parents.count(caller))
          continue;
        SmallVector<StringRef> cycle;
        for (Operation *node = caller; node; node = parents.lookup(node))
          if (!node->hasAttr("vrc.indirect_call_dispatch"))
            cycle.push_back(cast<LLVM::LLVMFuncOp>(node).getSymName());
        std::reverse(cycle.begin(), cycle.end());
        InFlightDiagnostic diagnostic = site.call.emitError(
            "an indirect call makes the Host call graph recursive: ");
        diagnostic << cast<LLVM::LLVMFuncOp>(caller).getSymName();
        for (StringRef name : cycle)
          diagnostic << " -> " << name;
        diagnostic << "; the Host does not support recursion";
        recursive = true;
        break;
      }
    }
    return failure(recursive);
  }
};

} // namespace
} // namespace vrc
