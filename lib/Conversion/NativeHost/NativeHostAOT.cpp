#include "VRC/Conversion/NativeHost.h"
#include "VRC/Conversion/Passes.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Async/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/raw_ostream.h"
#include <cstddef>

using namespace mlir;

namespace vrc {
namespace {
LogicalResult wrapAsyncExports(ModuleOp module,
                               const llvm::StringMap<FunctionType> &abi) {
  SmallVector<async::FuncOp> exports;
  for (auto function : module.getOps<async::FuncOp>())
    if (abi.count(function.getSymName()))
      exports.push_back(function);
  for (auto function : exports) {
    auto name = function.getSymName().str();
    auto internal = (llvm::Twine(name) + ".udoncl_native_async").str();
    auto target = StringAttr::get(module.getContext(), internal);
    if (module.lookupSymbol(internal) ||
        failed(SymbolTable::replaceAllSymbolUses(function, target, module)))
      return function.emitError(
          "cannot give native async export an internal symbol");
    function.setSymName(internal);
    function.setPrivate();
    OpBuilder builder(function);
    Location loc = function.getLoc();
    auto wrapper = func::FuncOp::create(builder, loc, name, abi.lookup(name));
    builder.setInsertionPointToStart(wrapper.addEntryBlock());
    auto call = async::CallOp::create(builder, loc, function.getSymName(),
                                      function.getFunctionType().getResults(),
                                      wrapper.getArguments());
    SmallVector<Value> results;
    for (Value result : call.getResults()) {
      auto wait = async::AwaitOp::create(builder, loc, result);
      llvm::append_range(results, wait->getResults());
    }
    func::ReturnOp::create(builder, loc, results);
  }
  return success();
}

LogicalResult splitCoroutines(llvm::Module &module) {
  llvm::PassBuilder builder;
  // Keep inner analysis managers alive while outer managers destroy proxies.
  llvm::LoopAnalysisManager loops;
  llvm::FunctionAnalysisManager functions;
  llvm::CGSCCAnalysisManager callGraph;
  llvm::ModuleAnalysisManager modules;
  builder.registerModuleAnalyses(modules);
  builder.registerCGSCCAnalyses(callGraph);
  builder.registerFunctionAnalyses(functions);
  builder.registerLoopAnalyses(loops);
  builder.crossRegisterProxies(loops, functions, callGraph, modules);
  llvm::ModulePassManager passes;
  if (auto error = builder.parsePassPipeline(
          passes, "coro-early,cgscc(coro-split),coro-cleanup")) {
    llvm::logAllUnhandledErrors(std::move(error), llvm::errs(),
                                "Native Host coroutine pipeline: ");
    return failure();
  }
  passes.run(module, modules);
  return success();
}

LogicalResult lowerCoroutineAllocator(llvm::Module &module) {
#ifdef _WIN32
  // The MSVC CRT supports malloc/free, but has no C11 aligned_alloc.
  // Coroutine lowering already deallocates with free. Use its matching
  // allocator only when the requested alignment is within its guarantee.
  auto *aligned = module.getFunction("aligned_alloc");
  if (!aligned)
    return success();
  auto unsupportedAlignment = [] {
    llvm::errs() << "Native Host coroutine allocation requires an unsupported "
                    "Windows alignment\n";
    return failure();
  };
  SmallVector<llvm::CallInst *> calls;
  for (llvm::User *user : aligned->users()) {
    auto *call = llvm::dyn_cast<llvm::CallInst>(user);
    if (!call || call->arg_size() != 2)
      return unsupportedAlignment();
    auto *alignment = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
    if (!alignment || !alignment->getValue().isPowerOf2() ||
        alignment->getValue().ugt(alignof(std::max_align_t)))
      return unsupportedAlignment();
    calls.push_back(call);
  }
  if (calls.empty())
    return success();
  auto *type = llvm::FunctionType::get(aligned->getReturnType(),
                                       {aligned->getArg(1)->getType()}, false);
  if (auto *malloc = module.getFunction("malloc");
      malloc &&
      (!malloc->isDeclaration() || malloc->getFunctionType() != type)) {
    llvm::errs() << "Native Host coroutine allocator conflicts with malloc\n";
    return failure();
  }
  auto malloc = module.getOrInsertFunction("malloc", type);
  for (auto *call : calls) {
    llvm::IRBuilder<> builder(call);
    call->replaceAllUsesWith(
        builder.CreateCall(malloc, call->getArgOperand(1)));
    call->eraseFromParent();
  }
  aligned->eraseFromParent();
#endif
  return success();
}
} // namespace

FailureOr<std::string> emitNativeHostBitcode(ModuleOp linkedHost,
                                             NativeHostMode mode) {
  MLIRContext &context = *linkedHost.getContext();
  registerBuiltinDialectTranslation(context);
  registerLLVMDialectTranslation(context);
  OwningOpRef<ModuleOp> host = cast<ModuleOp>(linkedHost->clone());
  PassManager native(&context);
  native.addPass(createLowerHostToNativePass());
  if (failed(native.run(*host)))
    return failure();

  if (mode != NativeHostMode::Sync) {
    // Keep the C export types while the common Async pass changes the internal
    // suspension-capable functions to return completion values.
    llvm::StringMap<FunctionType> abi;
    for (auto function : host->getOps<func::FuncOp>())
      if (function->hasAttr("vrc.export_id"))
        abi.try_emplace(function.getSymName(), function.getFunctionType());
    PassManager async(&context);
    async.addPass(createLowerHostToAsyncPass());
    if (failed(async.run(*host)) || failed(wrapAsyncExports(*host, abi)))
      return failure();
  }

  PassManager llvm(&context);
  llvm.addPass(createLowerHostDeviceToNativePass());
  if (mode != NativeHostMode::Sync) {
    llvm.addPass(createAsyncFuncToAsyncRuntimePass());
    llvm.addPass(createAsyncToAsyncRuntimePass());
    llvm.addPass(createAsyncRuntimeRefCountingPass());
    llvm.addPass(createConvertAsyncToLLVMPass());
  }
  llvm.addPass(createSCFToControlFlowPass());
  llvm.addPass(createArithToLLVMConversionPass());
  llvm.addPass(createConvertMathToLLVMPass());
  llvm.addPass(createConvertVectorToLLVMPass());
  llvm.addPass(createConvertIndexToLLVMPass());
  llvm.addPass(createFinalizeMemRefToLLVMConversionPass());
  llvm.addPass(createConvertControlFlowToLLVMPass());
  llvm.addPass(createConvertFuncToLLVMPass());
  llvm.addPass(createReconcileUnrealizedCastsPass());
  if (failed(llvm.run(*host)))
    return failure();

  llvm::LLVMContext llvmContext;
  auto bitcode =
      translateModuleToLLVMIR(*host, llvmContext, "udoncl-native-host");
  if (!bitcode ||
      (mode != NativeHostMode::Sync &&
       (failed(splitCoroutines(*bitcode)) ||
        failed(lowerCoroutineAllocator(*bitcode)))) ||
      llvm::verifyModule(*bitcode, &llvm::errs()))
    return failure();
  std::string bytes;
  llvm::raw_string_ostream stream(bytes);
  llvm::WriteBitcodeToFile(*bitcode, stream);
  return bytes;
}
} // namespace vrc
