// Clang emits some C library functions as LLVM intrinsics: the f32 math
// functions that cannot set errno (floorf, fmaxf, ...) and memmove. Udon has
// no native lowering for them: they are implemented by the C library
// (UdonLibC extern stubs or Picolibc code) that is linked into the Host with
// LinkHostLibraries. This pass turns those intrinsics back into calls of
// their C functions so that the linker resolves them like any other C call.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_REWRITEINTRINSICSTOLIBCALLSPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

/// The C library function an f32 math intrinsic computes, or an empty name.
/// llvm.intr.fabs is expanded natively before import and is not listed.
/// roundeven is rintf: without a floating-point environment the rounding
/// mode is always to nearest, ties to even. nearbyint differs from rint only
/// in not raising the inexact exception, so it is rintf too.
StringRef mathLibcallName(Operation *op) {
  return llvm::TypeSwitch<Operation *, StringRef>(op)
      .Case([](LLVM::FFloorOp) { return "floorf"; })
      .Case([](LLVM::FCeilOp) { return "ceilf"; })
      .Case([](LLVM::FTruncOp) { return "truncf"; })
      .Case([](LLVM::RoundOp) { return "roundf"; })
      .Case([](LLVM::RoundEvenOp) { return "rintf"; })
      .Case([](LLVM::RintOp) { return "rintf"; })
      .Case([](LLVM::NearbyintOp) { return "rintf"; })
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

struct RewriteIntrinsicsToLibcallsPass
    : impl::RewriteIntrinsicsToLibcallsPassBase<
          RewriteIntrinsicsToLibcallsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<std::pair<Operation *, StringRef>> math;
    SmallVector<LLVM::MemmoveOp> moves;
    module.walk([&](Operation *op) {
      if (auto move = dyn_cast<LLVM::MemmoveOp>(op)) {
        // A volatile memmove keeps its intrinsic and is rejected later.
        if (!move.getIsVolatile())
          moves.push_back(move);
        return;
      }
      StringRef name = mathLibcallName(op);
      if (!name.empty() && isScalarF32(op))
        math.push_back({op, name});
    });
    if (math.empty() && moves.empty())
      return;

    SymbolTable symbols(module);
    OpBuilder builder(module.getContext());
    Type f32 = builder.getF32Type();
    for (auto [op, name] : math) {
      auto type = LLVM::LLVMFunctionType::get(
          f32, SmallVector<Type>(op->getNumOperands(), f32));
      FailureOr<LLVM::LLVMFuncOp> function =
          getOrDeclare(op, name, type, symbols, builder);
      if (failed(function))
        return signalPassFailure();
      builder.setInsertionPoint(op);
      LLVM::CallOp call =
          createCall(builder, op->getLoc(), *function, op->getOperands());
      op->replaceAllUsesWith(call);
      op->erase();
    }
    // void *memmove(void *, const void *, size_t), with the 32-bit size_t of
    // the Udon ABI.
    auto pointer = LLVM::LLVMPointerType::get(module.getContext());
    Type i32 = builder.getI32Type();
    auto memmoveType =
        LLVM::LLVMFunctionType::get(pointer, {pointer, pointer, i32});
    for (LLVM::MemmoveOp move : moves) {
      FailureOr<LLVM::LLVMFuncOp> function =
          getOrDeclare(move, "memmove", memmoveType, symbols, builder);
      if (failed(function))
        return signalPassFailure();
      builder.setInsertionPoint(move);
      Value length = move.getLen();
      // The Udon raw address space is limited to signed i32, so every
      // representable i64 length is exact as i32.
      if (!length.getType().isInteger(32))
        length = LLVM::TruncOp::create(builder, move.getLoc(), i32, length);
      createCall(builder, move.getLoc(), *function,
                 {move.getDst(), move.getSrc(), length});
      move.erase();
    }
  }

  LLVM::CallOp createCall(OpBuilder &builder, Location loc,
                          LLVM::LLVMFuncOp function, ValueRange operands) {
    auto call = LLVM::CallOp::create(builder, loc, function, operands);
    call.setCConv(function.getCConv());
    return call;
  }

  /// The C function `name` for `op`: the existing llvm.func of that name
  /// when it has `type`, otherwise a new declaration.
  FailureOr<LLVM::LLVMFuncOp> getOrDeclare(Operation *op, StringRef name,
                                           LLVM::LLVMFunctionType type,
                                           SymbolTable &symbols,
                                           OpBuilder &builder) {
    auto enclosing = op->getParentOfType<LLVM::LLVMFuncOp>();
    if (enclosing && enclosing.getSymName() == name)
      return op->emitError()
             << "cannot rewrite " << op->getName() << " to a call of '" << name
             << "' inside '" << name << "' itself";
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
