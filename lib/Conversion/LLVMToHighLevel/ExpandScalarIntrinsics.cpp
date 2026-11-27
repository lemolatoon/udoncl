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

Value integerConstant(OpBuilder &builder, Location location, Type type,
                      int64_t value) {
  return LLVM::ConstantOp::create(builder, location, type,
                                  builder.getIntegerAttr(type, value));
}

/// The result and the overflow bit of an `llvm.intr.*.with.overflow` on i32
/// or i64, or failure for a form without an expansion.
FailureOr<std::pair<Value, Value>> expandOverflow(OpBuilder &builder,
                                                  Operation *op) {
  Location location = op->getLoc();
  Value lhs = op->getOperand(0);
  Value rhs = op->getOperand(1);
  Type type = lhs.getType();
  if (!type.isInteger(32) && !type.isInteger(64))
    return failure();
  bool word = type.isInteger(32);
  Type wide = builder.getI64Type();
  // A sum wraps exactly when it is below an operand, and a difference when
  // the subtrahend is above the minuend.
  if (isa<LLVM::UAddWithOverflowOp>(op)) {
    Value sum = LLVM::AddOp::create(builder, location, lhs, rhs);
    Value carry = LLVM::ICmpOp::create(builder, location,
                                       LLVM::ICmpPredicate::ult, sum, lhs);
    return std::make_pair(sum, carry);
  }
  if (isa<LLVM::USubWithOverflowOp>(op)) {
    Value difference = LLVM::SubOp::create(builder, location, lhs, rhs);
    Value borrow = LLVM::ICmpOp::create(builder, location,
                                        LLVM::ICmpPredicate::ult, lhs, rhs);
    return std::make_pair(difference, borrow);
  }
  // A signed sum overflows when both operands have the sign the sum lacks;
  // a difference when the operands differ in sign and the minuend and the
  // difference do.
  if (isa<LLVM::SAddWithOverflowOp, LLVM::SSubWithOverflowOp>(op)) {
    bool add = isa<LLVM::SAddWithOverflowOp>(op);
    Value result =
        add ? LLVM::AddOp::create(builder, location, lhs, rhs).getResult()
            : LLVM::SubOp::create(builder, location, lhs, rhs).getResult();
    Value first =
        LLVM::XOrOp::create(builder, location, lhs, add ? result : rhs);
    Value second =
        LLVM::XOrOp::create(builder, location, add ? rhs : lhs, result);
    Value flips = LLVM::AndOp::create(builder, location, first, second);
    Value overflow =
        LLVM::ICmpOp::create(builder, location, LLVM::ICmpPredicate::slt, flips,
                             integerConstant(builder, location, type, 0));
    return std::make_pair(result, overflow);
  }
  // An i32 product is exact in i64. Clang uses the unsigned form for checked
  // allocation-size arithmetic at -O1.
  if (word && isa<LLVM::UMulWithOverflowOp, LLVM::SMulWithOverflowOp>(op)) {
    bool isSigned = isa<LLVM::SMulWithOverflowOp>(op);
    auto extend = [&](Value value) -> Value {
      if (isSigned)
        return LLVM::SExtOp::create(builder, location, wide, value);
      return LLVM::ZExtOp::create(builder, location, wide, value);
    };
    Value wideLhs = extend(lhs);
    Value wideRhs = extend(rhs);
    Value wideProduct =
        LLVM::MulOp::create(builder, location, wideLhs, wideRhs);
    Value product = LLVM::TruncOp::create(builder, location, type, wideProduct);
    Value overflow;
    if (isSigned) {
      Value wrapped = LLVM::SExtOp::create(builder, location, wide, product);
      overflow = LLVM::ICmpOp::create(
          builder, location, LLVM::ICmpPredicate::ne, wideProduct, wrapped);
    } else {
      Value maximum = integerConstant(builder, location, wide, UINT32_MAX);
      overflow = LLVM::ICmpOp::create(
          builder, location, LLVM::ICmpPredicate::ugt, wideProduct, maximum);
    }
    return std::make_pair(product, overflow);
  }
  // There is no wider integer for an i64 product. The wrapped unsigned
  // product overflowed exactly when the multiplier is not zero and the
  // product divided by it is not the multiplicand. A zero multiplier is
  // replaced by one in the division, which would otherwise be undefined.
  if (!word && isa<LLVM::UMulWithOverflowOp>(op)) {
    Value zero = integerConstant(builder, location, type, 0);
    Value one = integerConstant(builder, location, type, 1);
    Value product = LLVM::MulOp::create(builder, location, lhs, rhs);
    Value isZero = LLVM::ICmpOp::create(builder, location,
                                        LLVM::ICmpPredicate::eq, rhs, zero);
    Value divisor = LLVM::SelectOp::create(builder, location, isZero, one, rhs);
    Value quotient = LLVM::UDivOp::create(builder, location, product, divisor);
    Value changed = LLVM::ICmpOp::create(
        builder, location, LLVM::ICmpPredicate::ne, quotient, lhs);
    Value nonzero = LLVM::ICmpOp::create(builder, location,
                                         LLVM::ICmpPredicate::ne, rhs, zero);
    Value overflow = LLVM::AndOp::create(builder, location, nonzero, changed);
    return std::make_pair(product, overflow);
  }
  return failure();
}

/// The magnitude of an i32 or i64. The negation of the minimum wraps to
/// itself, which refines the poison result that is_int_min_poison allows.
void expandAbsolute(OpBuilder &builder, LLVM::AbsOp op) {
  Location location = op.getLoc();
  Value value = op.getIn();
  Value zero = integerConstant(builder, location, value.getType(), 0);
  Value negative = LLVM::ICmpOp::create(builder, location,
                                        LLVM::ICmpPredicate::slt, value, zero);
  Value negated = LLVM::SubOp::create(builder, location, zero, value);
  Value magnitude =
      LLVM::SelectOp::create(builder, location, negative, negated, value);
  op.getResult().replaceAllUsesWith(magnitude);
  op.erase();
}

struct ExpandScalarIntrinsicsPass
    : impl::ExpandScalarIntrinsicsPassBase<ExpandScalarIntrinsicsPass> {
  void runOnOperation() override {
    SmallVector<Operation *> overflows;
    SmallVector<LLVM::AbsOp> absolutes;
    getOperation().walk([&](Operation *op) {
      if (auto absolute = dyn_cast<LLVM::AbsOp>(op)) {
        Type type = absolute.getType();
        if (type.isInteger(32) || type.isInteger(64))
          absolutes.push_back(absolute);
        return;
      }
      if (isa<LLVM::UAddWithOverflowOp, LLVM::USubWithOverflowOp,
              LLVM::UMulWithOverflowOp, LLVM::SAddWithOverflowOp,
              LLVM::SSubWithOverflowOp, LLVM::SMulWithOverflowOp>(op))
        overflows.push_back(op);
    });
    OpBuilder builder(&getContext());
    for (LLVM::AbsOp op : absolutes) {
      builder.setInsertionPoint(op);
      expandAbsolute(builder, op);
    }
    for (Operation *op : overflows) {
      // Another user of the structure, or a form without an expansion (the
      // signed i64 product), keeps the intrinsic, which the scalar recovery
      // then rejects.
      FailureOr<SmallVector<LLVM::ExtractValueOp>> extracts =
          overflowExtracts(op);
      if (failed(extracts))
        continue;
      builder.setInsertionPoint(op);
      FailureOr<std::pair<Value, Value>> expanded = expandOverflow(builder, op);
      if (failed(expanded))
        continue;
      replaceOverflowIntrinsic(op, *extracts, expanded->first,
                               expanded->second);
    }
  }
};

} // namespace
} // namespace vrc
