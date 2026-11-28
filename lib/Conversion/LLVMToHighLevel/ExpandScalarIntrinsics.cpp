// Clang emits some integer operations of C as LLVM intrinsics that have no
// Udon extern. This pass expands them into scalar LLVM operations, which the
// Host recovery raises like any other C arithmetic. The intrinsics that
// return a structure (llvm.intr.*.with.overflow) would otherwise stop the
// scalar Host recovery, which accepts no aggregate values.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallVector.h"
#include <iterator>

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

/// The clamped result of llvm.intr.usub.sat (0 when the subtrahend is above
/// the minuend) or llvm.intr.uadd.sat (all ones when the sum is below an
/// operand) from the wrapped result.
void expandSaturating(OpBuilder &builder, Operation *op) {
  Location location = op->getLoc();
  Value lhs = op->getOperand(0);
  Value rhs = op->getOperand(1);
  Type type = lhs.getType();
  Value clamped;
  if (isa<LLVM::USubSat>(op)) {
    Value difference = LLVM::SubOp::create(builder, location, lhs, rhs);
    Value borrow = LLVM::ICmpOp::create(builder, location,
                                        LLVM::ICmpPredicate::ult, lhs, rhs);
    Value zero = integerConstant(builder, location, type, 0);
    clamped =
        LLVM::SelectOp::create(builder, location, borrow, zero, difference);
  } else {
    Value sum = LLVM::AddOp::create(builder, location, lhs, rhs);
    Value carry = LLVM::ICmpOp::create(builder, location,
                                       LLVM::ICmpPredicate::ult, sum, lhs);
    Value ones = integerConstant(builder, location, type, -1);
    clamped = LLVM::SelectOp::create(builder, location, carry, ones, sum);
  }
  op->getResult(0).replaceAllUsesWith(clamped);
  op->erase();
}

/// The three-way comparison of llvm.intr.scmp (signed) or llvm.intr.ucmp
/// (unsigned), which Clang forms from `(a > b) - (a < b)`: the difference of
/// the two comparisons, each zero-extended to the result type, which may
/// differ from the operand type.
void expandThreeWay(OpBuilder &builder, Operation *op) {
  Location location = op->getLoc();
  Value lhs = op->getOperand(0);
  Value rhs = op->getOperand(1);
  Type type = op->getResult(0).getType();
  bool isSigned = isa<LLVM::SCmpOp>(op);
  Value greater = LLVM::ICmpOp::create(
      builder, location,
      isSigned ? LLVM::ICmpPredicate::sgt : LLVM::ICmpPredicate::ugt, lhs, rhs);
  Value less = LLVM::ICmpOp::create(
      builder, location,
      isSigned ? LLVM::ICmpPredicate::slt : LLVM::ICmpPredicate::ult, lhs, rhs);
  Value greaterValue = LLVM::ZExtOp::create(builder, location, type, greater);
  Value lessValue = LLVM::ZExtOp::create(builder, location, type, less);
  Value order = LLVM::SubOp::create(builder, location, greaterValue, lessValue);
  op->getResult(0).replaceAllUsesWith(order);
  op->erase();
}

/// The classes of llvm.is.fpclass in the order of the f32 magnitude bits,
/// with their mask bits for negative and positive values (one bit for both
/// signs of a NaN) and their magnitude interval.
struct FloatClass {
  unsigned negativeBit;
  unsigned positiveBit;
  uint32_t low;
  uint32_t high;
};
constexpr FloatClass floatClasses[] = {
    {5, 6, 0, 0},                   // zero
    {4, 7, 1, 0x007fffff},          // subnormal
    {3, 8, 0x00800000, 0x7f7fffff}, // normal
    {2, 9, 0x7f800000, 0x7f800000}, // infinity
    {0, 0, 0x7f800001, 0x7fbfffff}, // signaling NaN
    {1, 1, 0x7fc00000, 0x7fffffff}, // quiet NaN
};

/// Whether the f32 `x` is in one of the classes of `mask`, from its bits:
/// the classes that `mask` holds for both signs form intervals of the
/// magnitude, each one comparison, and the classes of one sign also test
/// the sign bit.
Value expandFloatClass(OpBuilder &builder, Location location, Value x,
                       uint32_t mask) {
  Type boolean = builder.getI1Type();
  mask &= 0x3ff;
  if (mask == 0 || mask == 0x3ff)
    return LLVM::ConstantOp::create(builder, location, boolean,
                                    builder.getBoolAttr(mask != 0));
  Type word = builder.getI32Type();
  Value bits = LLVM::BitcastOp::create(builder, location, word, x);
  Value magnitude =
      LLVM::AndOp::create(builder, location, bits,
                          integerConstant(builder, location, word, 0x7fffffff));
  auto has = [&](unsigned bit) { return (mask >> bit & 1) != 0; };
  auto compare = [&](LLVM::ICmpPredicate predicate, Value lhs,
                     uint32_t rhs) -> Value {
    Value constant =
        integerConstant(builder, location, word, static_cast<int32_t>(rhs));
    return LLVM::ICmpOp::create(builder, location, predicate, lhs, constant);
  };
  // The magnitude is non-negative, so signed comparisons order it.
  auto interval = [&](uint32_t low, uint32_t high) -> Value {
    if (low == high)
      return compare(LLVM::ICmpPredicate::eq, magnitude, low);
    if (low == 0)
      return compare(LLVM::ICmpPredicate::sle, magnitude, high);
    if (high == 0x7fffffff)
      return compare(LLVM::ICmpPredicate::sge, magnitude, low);
    Value offset = LLVM::SubOp::create(
        builder, location, magnitude,
        integerConstant(builder, location, word, static_cast<int32_t>(low)));
    return compare(LLVM::ICmpPredicate::ult, offset, high - low + 1);
  };
  auto either = [&](Value lhs, Value rhs) -> Value {
    if (!lhs)
      return rhs;
    return LLVM::OrOp::create(builder, location, lhs, rhs);
  };
  // The union of the magnitude intervals of the selected classes.
  auto classes = [&](auto selected) -> Value {
    Value result;
    for (size_t index = 0; index < std::size(floatClasses);) {
      if (!selected(floatClasses[index])) {
        ++index;
        continue;
      }
      size_t last = index;
      while (last + 1 < std::size(floatClasses) &&
             selected(floatClasses[last + 1]))
        ++last;
      result = either(
          result, interval(floatClasses[index].low, floatClasses[last].high));
      index = last + 1;
    }
    return result;
  };
  Value result = classes([&](const FloatClass &c) {
    return has(c.negativeBit) && has(c.positiveBit);
  });
  auto oneSign = [&](bool negative) {
    Value inClass = classes([&](const FloatClass &c) {
      return has(negative ? c.negativeBit : c.positiveBit) &&
             !has(negative ? c.positiveBit : c.negativeBit);
    });
    if (!inClass)
      return;
    Value sign =
        compare(negative ? LLVM::ICmpPredicate::slt : LLVM::ICmpPredicate::sge,
                bits, 0);
    result =
        either(result, LLVM::AndOp::create(builder, location, sign, inClass));
  };
  oneSign(true);
  oneSign(false);
  return result;
}

struct ExpandScalarIntrinsicsPass
    : impl::ExpandScalarIntrinsicsPassBase<ExpandScalarIntrinsicsPass> {
  void runOnOperation() override {
    SmallVector<Operation *> overflows;
    SmallVector<LLVM::AbsOp> absolutes;
    SmallVector<LLVM::IsFPClass> classifications;
    SmallVector<Operation *> saturating;
    SmallVector<Operation *> threeWay;
    getOperation().walk([&](Operation *op) {
      if (isa<LLVM::USubSat, LLVM::UAddSat>(op)) {
        if (isa<IntegerType>(op->getResult(0).getType()))
          saturating.push_back(op);
        return;
      }
      if (isa<LLVM::SCmpOp, LLVM::UCmpOp>(op)) {
        // Host has no vectors.
        if (isa<IntegerType>(op->getResult(0).getType()))
          threeWay.push_back(op);
        return;
      }
      if (auto classification = dyn_cast<LLVM::IsFPClass>(op)) {
        // Host has no f64 storage and no vectors.
        if (classification.getIn().getType().isF32())
          classifications.push_back(classification);
        return;
      }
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
    for (LLVM::IsFPClass op : classifications) {
      builder.setInsertionPoint(op);
      Value result =
          expandFloatClass(builder, op.getLoc(), op.getIn(), op.getBit());
      op.getResult().replaceAllUsesWith(result);
      op.erase();
    }
    for (Operation *op : saturating) {
      builder.setInsertionPoint(op);
      expandSaturating(builder, op);
    }
    for (Operation *op : threeWay) {
      builder.setInsertionPoint(op);
      expandThreeWay(builder, op);
    }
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
