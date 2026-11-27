// Clang emits some integer operations of C as LLVM intrinsics that have no
// Udon extern. This pass expands them into scalar LLVM operations, which the
// Host recovery raises like any other C arithmetic. The intrinsics that
// return a structure (llvm.intr.*.with.overflow) would otherwise stop the
// scalar Host recovery, which accepts no aggregate values.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_EXPANDSCALARINTRINSICSPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

/// The extractvalue users of an overflow intrinsic, or failure when the
/// structure has another user. Each extracts the result (0) or the overflow
/// bit (1).
FailureOr<SmallVector<LLVM::ExtractValueOp>> overflowExtracts(Operation *op) {
  SmallVector<LLVM::ExtractValueOp> extracts;
  for (Operation *user : op->getResult(0).getUsers()) {
    auto extract = dyn_cast<LLVM::ExtractValueOp>(user);
    if (!extract || extract.getPosition().size() != 1 ||
        extract.getPosition().front() > 1)
      return failure();
    extracts.push_back(extract);
  }
  return extracts;
}

/// Replaces the extracts of an overflow intrinsic with `result` and
/// `overflow` and erases the intrinsic.
void replaceOverflowIntrinsic(Operation *op,
                              ArrayRef<LLVM::ExtractValueOp> extracts,
                              Value result, Value overflow) {
  for (LLVM::ExtractValueOp extract : extracts) {
    extract.getResult().replaceAllUsesWith(
        extract.getPosition().front() == 0 ? result : overflow);
    extract.erase();
  }
  op->erase();
}

/// The unsigned i32 product and whether it wraps: the product of the
/// zero-extended operands is exact in i64. Clang uses the intrinsic for
/// checked allocation-size arithmetic at -O1.
void expandUnsignedMultiplyWord(OpBuilder &builder, LLVM::UMulWithOverflowOp op,
                                ArrayRef<LLVM::ExtractValueOp> extracts) {
  Location location = op.getLoc();
  Type wide = builder.getI64Type();
  Value lhs = LLVM::ZExtOp::create(builder, location, wide, op->getOperand(0));
  Value rhs = LLVM::ZExtOp::create(builder, location, wide, op->getOperand(1));
  Value wideProduct = LLVM::MulOp::create(builder, location, lhs, rhs);
  Value product = LLVM::TruncOp::create(builder, location, builder.getI32Type(),
                                        wideProduct);
  Value maximum = LLVM::ConstantOp::create(
      builder, location, wide, builder.getI64IntegerAttr(UINT32_MAX));
  Value overflow = LLVM::ICmpOp::create(
      builder, location, LLVM::ICmpPredicate::ugt, wideProduct, maximum);
  replaceOverflowIntrinsic(op, extracts, product, overflow);
}

struct ExpandScalarIntrinsicsPass
    : impl::ExpandScalarIntrinsicsPassBase<ExpandScalarIntrinsicsPass> {
  void runOnOperation() override {
    SmallVector<LLVM::UMulWithOverflowOp> multiplies;
    getOperation().walk([&](LLVM::UMulWithOverflowOp op) {
      if (op->getOperand(0).getType().isInteger(32))
        multiplies.push_back(op);
    });
    OpBuilder builder(&getContext());
    for (LLVM::UMulWithOverflowOp op : multiplies) {
      // Another user of the structure keeps the intrinsic, which the scalar
      // recovery then rejects.
      FailureOr<SmallVector<LLVM::ExtractValueOp>> extracts =
          overflowExtracts(op);
      if (failed(extracts))
        continue;
      builder.setInsertionPoint(op);
      expandUnsignedMultiplyWord(builder, op, *extracts);
    }
  }
};

} // namespace
} // namespace vrc
