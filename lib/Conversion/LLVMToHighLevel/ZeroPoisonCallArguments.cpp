// When every call of an internal function passes the same constant for a
// parameter, Clang's IPSCCP uses the constant in the function and passes
// poison in the calls. The Host recovery raises no llvm.mlir.poison, and
// poison may be refined to any value, so this pass turns a scalar poison
// whose only uses are call operands into a zero of its type.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_ZEROPOISONCALLARGUMENTSPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

/// The zero of an integer, float or pointer type, or null for another type.
Value zeroOf(OpBuilder &builder, Location location, Type type) {
  if (isa<LLVM::LLVMPointerType>(type))
    return LLVM::ZeroOp::create(builder, location, type);
  if (isa<IntegerType>(type))
    return LLVM::ConstantOp::create(builder, location, type,
                                    builder.getIntegerAttr(type, 0));
  if (auto floatType = dyn_cast<FloatType>(type))
    return LLVM::ConstantOp::create(builder, location, type,
                                    builder.getFloatAttr(floatType, 0.0));
  return {};
}

struct ZeroPoisonCallArgumentsPass
    : impl::ZeroPoisonCallArgumentsPassBase<ZeroPoisonCallArgumentsPass> {
  void runOnOperation() override {
    SmallVector<LLVM::PoisonOp> poisons;
    getOperation().walk([&](LLVM::PoisonOp poison) {
      Value value = poison.getResult();
      if (!value.use_empty() &&
          llvm::all_of(value.getUsers(),
                       [](Operation *user) { return isa<LLVM::CallOp>(user); }))
        poisons.push_back(poison);
    });
    OpBuilder builder(&getContext());
    for (LLVM::PoisonOp poison : poisons) {
      builder.setInsertionPoint(poison);
      Value zero = zeroOf(builder, poison.getLoc(), poison.getType());
      if (!zero)
        continue;
      poison.getResult().replaceAllUsesWith(zero);
      poison.erase();
    }
  }
};

} // namespace
} // namespace vrc
