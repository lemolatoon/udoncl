// Clang emits the C math functions that cannot set errno (floorf, fmaxf, ...)
// as LLVM intrinsics. Udon has no instruction for them: they are implemented
// by the C library (UdonLibC extern stubs or Picolibc code) that is linked
// into the Host with LinkHostLibraries. This pass turns every scalar f32 math
// intrinsic back into a call of its C function so that the linker resolves
// it like any other C call.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_REWRITEMATHINTRINSICSTOLIBCALLSPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

/// The C library function an f32 math intrinsic computes, or an empty name.
/// llvm.intr.fabs is expanded natively before import and is not listed.
/// roundeven is rintf: without a floating-point environment the rounding
/// mode is always to nearest, ties to even.
StringRef libcallName(Operation *op) {
  return llvm::TypeSwitch<Operation *, StringRef>(op)
      .Case([](LLVM::FFloorOp) { return "floorf"; })
      .Case([](LLVM::FCeilOp) { return "ceilf"; })
      .Case([](LLVM::FTruncOp) { return "truncf"; })
      .Case([](LLVM::RoundOp) { return "roundf"; })
      .Case([](LLVM::RoundEvenOp) { return "rintf"; })
      .Case([](LLVM::RintOp) { return "rintf"; })
      .Case([](LLVM::SqrtOp) { return "sqrtf"; })
      .Case([](LLVM::ExpOp) { return "expf"; })
      .Case([](LLVM::Exp2Op) { return "exp2f"; })
      .Case([](LLVM::LogOp) { return "logf"; })
      .Case([](LLVM::Log2Op) { return "log2f"; })
      .Case([](LLVM::Log10Op) { return "log10f"; })
      .Case([](LLVM::SinOp) { return "sinf"; })
      .Case([](LLVM::CosOp) { return "cosf"; })
      .Case([](LLVM::TanOp) { return "tanf"; })
      .Case([](LLVM::PowOp) { return "powf"; })
      .Case([](LLVM::MaxNumOp) { return "fmaxf"; })
      .Case([](LLVM::MinNumOp) { return "fminf"; })
      .Case([](LLVM::CopySignOp) { return "copysignf"; })
      .Case([](LLVM::FMAOp) { return "fmaf"; })
      .Default([](Operation *) { return StringRef(); });
}

/// Only scalar f32 forms have a C function here: Host has no f64 storage and
/// no vectors.
bool isScalarF32(Operation *op) {
  auto isF32 = [](Type type) { return type.isF32(); };
  return op->getNumResults() == 1 && op->getResult(0).getType().isF32() &&
         llvm::all_of(op->getOperandTypes(), isF32);
}

struct RewriteMathIntrinsicsToLibcallsPass
    : impl::RewriteMathIntrinsicsToLibcallsPassBase<
          RewriteMathIntrinsicsToLibcallsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<std::pair<Operation *, StringRef>> intrinsics;
    module.walk([&](Operation *op) {
      StringRef name = libcallName(op);
      if (!name.empty() && isScalarF32(op))
        intrinsics.push_back({op, name});
    });
    if (intrinsics.empty())
      return;

    SymbolTable symbols(module);
    OpBuilder builder(module.getContext());
    for (auto [op, name] : intrinsics) {
      FailureOr<LLVM::LLVMFuncOp> function =
          getOrDeclare(op, name, symbols, builder);
      if (failed(function))
        return signalPassFailure();
      builder.setInsertionPoint(op);
      auto call = LLVM::CallOp::create(builder, op->getLoc(), *function,
                                       op->getOperands());
      call.setCConv(function->getCConv());
      op->replaceAllUsesWith(call);
      op->erase();
    }
  }

  /// The C function `name` for `op`: the existing llvm.func of that name
  /// when it has the f32 signature, otherwise a new declaration.
  FailureOr<LLVM::LLVMFuncOp> getOrDeclare(Operation *op, StringRef name,
                                           SymbolTable &symbols,
                                           OpBuilder &builder) {
    auto enclosing = op->getParentOfType<LLVM::LLVMFuncOp>();
    if (enclosing && enclosing.getSymName() == name)
      return op->emitError()
             << "cannot rewrite " << op->getName() << " to a call of '" << name
             << "' inside '" << name << "' itself";
    Type f32 = builder.getF32Type();
    auto type = LLVM::LLVMFunctionType::get(
        f32, SmallVector<Type>(op->getNumOperands(), f32));
    Operation *symbol = symbols.lookup(name);
    if (!symbol) {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(getOperation().getBody());
      auto declaration =
          LLVM::LLVMFuncOp::create(builder, op->getLoc(), name, type);
      symbols.insert(declaration);
      return declaration;
    }
    auto function = dyn_cast<LLVM::LLVMFuncOp>(symbol);
    if (function && function.getFunctionType() == type)
      return function;
    InFlightDiagnostic diagnostic = op->emitError()
                                    << "cannot rewrite " << op->getName()
                                    << " to a call of '" << name
                                    << "': the symbol has another type";
    diagnostic.attachNote(symbol->getLoc()) << "'" << name << "' declared here";
    return diagnostic;
  }
};

} // namespace
} // namespace vrc
