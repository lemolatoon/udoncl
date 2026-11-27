#include "LegalizeHostArith.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;

namespace vrc {
namespace {
Value constant(OpBuilder &builder, Location location, Type type,
               int64_t value) {
  return arith::ConstantOp::create(builder, location, type,
                                   builder.getIntegerAttr(type, value));
}

bool narrow(Type type) {
  return type.isInteger(1) || type.isInteger(8) || type.isInteger(16);
}

/// Sign-extends an i16 to i32. The Udon heap holds an i16 zero-extended in a
/// SystemInt32, so flipping its sign bit and subtracting the sign bit
/// sign-extends it.
Value signExtendHalf(OpBuilder &builder, Location location, Value half) {
  Type word = builder.getI32Type();
  Value zeroExtended = arith::ExtUIOp::create(builder, location, word, half);
  Value sign = constant(builder, location, word, 0x8000);
  Value flipped = arith::XOrIOp::create(builder, location, zeroExtended, sign);
  return arith::SubIOp::create(builder, location, flipped, sign);
}

/// Integer casts. The Udon lowering converts between i32 and i64 and between
/// i32 and i1, i8 and i16 (other than an i16 sign extension), which the Udon
/// heap holds as SystemInt32 values. The other casts go through i32.
LogicalResult legalizeCast(RewriterBase &rewriter, Operation *op) {
  Location location = op->getLoc();
  Type word = rewriter.getI32Type();
  Value input = op->getOperand(0);
  Type source = input.getType();
  Type target = op->getResult(0).getType();
  if (isa<arith::ExtUIOp, arith::ExtSIOp>(op)) {
    bool isSigned = isa<arith::ExtSIOp>(op);
    if (isSigned && source.isInteger(16)) {
      Value extended = signExtendHalf(rewriter, location, input);
      if (target.isInteger(64))
        extended = arith::ExtSIOp::create(rewriter, location, target, extended);
      rewriter.replaceOp(op, extended);
      return success();
    }
    if (!narrow(source) || !target.isInteger(64))
      return failure();
    // A narrow value extended to i32 fits in it, so the extension to i64 is
    // signed for both kinds: SystemConvert.ToInt64 is one extern.
    Value extended =
        isSigned ? arith::ExtSIOp::create(rewriter, location, word, input)
                       .getResult()
                 : arith::ExtUIOp::create(rewriter, location, word, input)
                       .getResult();
    rewriter.replaceOpWithNewOp<arith::ExtSIOp>(op, target, extended);
    return success();
  }
  auto truncation = dyn_cast<arith::TruncIOp>(op);
  if (!truncation)
    return failure();
  bool fromWide = source.isInteger(64);
  if (target.isInteger(1)) {
    // A truncation to i1 keeps the lowest bit.
    Value value = input;
    if (fromWide)
      value = arith::TruncIOp::create(rewriter, location, word, value);
    else if (narrow(source))
      value = arith::ExtUIOp::create(rewriter, location, word, value);
    else if (!source.isInteger(32))
      return failure();
    Value one = constant(rewriter, location, word, 1);
    Value zero = constant(rewriter, location, word, 0);
    Value bit = arith::AndIOp::create(rewriter, location, value, one);
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, arith::CmpIPredicate::ne,
                                               bit, zero);
    return success();
  }
  if (!fromWide || !narrow(target))
    return failure();
  Value low = arith::TruncIOp::create(rewriter, location, word, input);
  rewriter.replaceOpWithNewOp<arith::TruncIOp>(op, target, low);
  return success();
}

/// The logical right shift of an i64. Udon has only the arithmetic shift of
/// SystemInt64, which fills with the sign bit; a mask clears its copies.
Value logicalShiftRight(OpBuilder &builder, Location location, Value value,
                        Value amount) {
  Type type = value.getType();
  llvm::APInt constantAmount;
  if (matchPattern(amount, m_ConstantInt(&constantAmount)) &&
      constantAmount.ult(64)) {
    unsigned bits = static_cast<unsigned>(constantAmount.getZExtValue());
    if (!bits)
      return value;
    Value mask = arith::ConstantOp::create(
        builder, location, type,
        builder.getIntegerAttr(type,
                               llvm::APInt::getLowBitsSet(64, 64 - bits)));
    Value shifted = arith::ShRSIOp::create(builder, location, value, amount);
    return arith::AndIOp::create(builder, location, shifted, mask);
  }
  // The sign bit shifted arithmetically by the amount covers the copies of
  // the sign bit and one more bit; shifting it left by one drops that bit,
  // also for a zero amount.
  Value sign = arith::ConstantOp::create(
      builder, location, type,
      builder.getIntegerAttr(type, llvm::APInt::getSignMask(64)));
  Value one = constant(builder, location, type, 1);
  Value ones = constant(builder, location, type, -1);
  Value shifted = arith::ShRSIOp::create(builder, location, value, amount);
  Value copies = arith::ShRSIOp::create(builder, location, sign, amount);
  Value high = arith::ShLIOp::create(builder, location, copies, one);
  Value mask = arith::XOrIOp::create(builder, location, high, ones);
  return arith::AndIOp::create(builder, location, shifted, mask);
}

LogicalResult legalizeShift(RewriterBase &rewriter, arith::ShRUIOp shift) {
  rewriter.replaceOp(shift, logicalShiftRight(rewriter, shift.getLoc(),
                                              shift.getLhs(), shift.getRhs()));
  return success();
}

/// The unsigned quotient of i64 values from signed operations (Hacker's
/// Delight, 9-3); Udon divides SystemInt64 values only as signed values.
Value unsignedQuotient(OpBuilder &builder, Location location, Value dividend,
                       Value divisor) {
  Type type = dividend.getType();
  Value zero = constant(builder, location, type, 0);
  Value one = constant(builder, location, type, 1);
  // A divisor of 2^63 or more, negative as a signed value, goes into the
  // dividend at most once.
  auto largeQuotient = [&] {
    Value above = arith::CmpIOp::create(
        builder, location, arith::CmpIPredicate::uge, dividend, divisor);
    return arith::SelectOp::create(builder, location, above, one, zero)
        .getResult();
  };
  llvm::APInt constantDivisor;
  bool known = matchPattern(divisor, m_ConstantInt(&constantDivisor));
  if (known && constantDivisor.isNegative())
    return largeQuotient();
  // A smaller divisor divides the halved dividend, which is non-negative, as
  // a signed value. The doubled quotient is at most one below the exact
  // quotient, and the remainder, which is then below twice the divisor,
  // tells whether it is.
  Value half = logicalShiftRight(builder, location, dividend, one);
  Value halfQuotient = arith::DivSIOp::create(builder, location, half, divisor);
  Value estimate = arith::ShLIOp::create(builder, location, halfQuotient, one);
  Value product = arith::MulIOp::create(builder, location, estimate, divisor);
  Value remainder = arith::SubIOp::create(builder, location, dividend, product);
  Value isShort = arith::CmpIOp::create(
      builder, location, arith::CmpIPredicate::uge, remainder, divisor);
  Value correction =
      arith::SelectOp::create(builder, location, isShort, one, zero);
  Value smallQuotient =
      arith::AddIOp::create(builder, location, estimate, correction);
  if (known)
    return smallQuotient;
  // Both quotients are computed: the signed division by a negative divisor
  // cannot overflow, and a zero divisor is undefined for udiv too.
  Value large = largeQuotient();
  Value negative = arith::CmpIOp::create(
      builder, location, arith::CmpIPredicate::slt, divisor, zero);
  return arith::SelectOp::create(builder, location, negative, large,
                                 smallQuotient);
}

LogicalResult legalizeDivision(RewriterBase &rewriter, Operation *op) {
  Location location = op->getLoc();
  Value dividend = op->getOperand(0);
  Value divisor = op->getOperand(1);
  Value quotient = unsignedQuotient(rewriter, location, dividend, divisor);
  if (isa<arith::DivUIOp>(op)) {
    rewriter.replaceOp(op, quotient);
    return success();
  }
  Value product = arith::MulIOp::create(rewriter, location, quotient, divisor);
  rewriter.replaceOpWithNewOp<arith::SubIOp>(op, dividend, product);
  return success();
}

/// Float comparisons. The System.Single comparison externs are C#
/// comparisons: ==, <, <=, > and >= are false and != is true when an operand
/// is NaN, so they are oeq, olt, ole, ogt, oge and une; the Udon lowering
/// also expands uno (x != x is true exactly for NaN). The other predicates
/// are composed from them.
LogicalResult legalizeFloatCompare(RewriterBase &rewriter,
                                   arith::CmpFOp compare) {
  Location location = compare.getLoc();
  Value lhs = compare.getLhs();
  Value rhs = compare.getRhs();
  auto make = [&](arith::CmpFPredicate predicate) {
    return arith::CmpFOp::create(rewriter, location, predicate, lhs, rhs)
        .getResult();
  };
  switch (compare.getPredicate()) {
  case arith::CmpFPredicate::ONE: {
    // The ordered inequality is false for NaN.
    Value less = make(arith::CmpFPredicate::OLT);
    Value greater = make(arith::CmpFPredicate::OGT);
    rewriter.replaceOpWithNewOp<arith::OrIOp>(compare, less, greater);
    return success();
  }
  case arith::CmpFPredicate::UEQ: {
    Value unordered = make(arith::CmpFPredicate::UNO);
    Value equal = make(arith::CmpFPredicate::OEQ);
    rewriter.replaceOpWithNewOp<arith::OrIOp>(compare, unordered, equal);
    return success();
  }
  case arith::CmpFPredicate::AlwaysTrue:
  case arith::CmpFPredicate::AlwaysFalse:
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        compare, rewriter.getBoolAttr(compare.getPredicate() ==
                                      arith::CmpFPredicate::AlwaysTrue));
    return success();
  default:
    break;
  }
  // The other unordered predicates, and ord, negate the ordered predicate
  // (or uno) they complement.
  std::optional<arith::CmpFPredicate> complement;
  switch (compare.getPredicate()) {
  case arith::CmpFPredicate::ULT:
    complement = arith::CmpFPredicate::OGE;
    break;
  case arith::CmpFPredicate::ULE:
    complement = arith::CmpFPredicate::OGT;
    break;
  case arith::CmpFPredicate::UGT:
    complement = arith::CmpFPredicate::OLE;
    break;
  case arith::CmpFPredicate::UGE:
    complement = arith::CmpFPredicate::OLT;
    break;
  case arith::CmpFPredicate::ORD:
    complement = arith::CmpFPredicate::UNO;
    break;
  default:
    return failure();
  }
  Value trueValue =
      arith::ConstantOp::create(rewriter, location, rewriter.getBoolAttr(true));
  rewriter.replaceOpWithNewOp<arith::XOrIOp>(compare, make(*complement),
                                             trueValue);
  return success();
}

bool needsLegalization(Operation *op) {
  if (auto compare = dyn_cast<arith::CmpFOp>(op)) {
    switch (compare.getPredicate()) {
    case arith::CmpFPredicate::OEQ:
    case arith::CmpFPredicate::OLT:
    case arith::CmpFPredicate::OLE:
    case arith::CmpFPredicate::OGT:
    case arith::CmpFPredicate::OGE:
    case arith::CmpFPredicate::UNE:
    case arith::CmpFPredicate::UNO:
      return false;
    default:
      return true;
    }
  }
  if (isa<arith::DivUIOp, arith::RemUIOp>(op))
    return op->getResult(0).getType().isInteger(64);
  if (auto shift = dyn_cast<arith::ShRUIOp>(op))
    return shift.getType().isInteger(64);
  if (isa<arith::ExtUIOp, arith::ExtSIOp>(op)) {
    Type source = op->getOperand(0).getType();
    Type target = op->getResult(0).getType();
    return (narrow(source) && target.isInteger(64)) ||
           (isa<arith::ExtSIOp>(op) && source.isInteger(16));
  }
  if (isa<arith::TruncIOp>(op)) {
    Type source = op->getOperand(0).getType();
    Type target = op->getResult(0).getType();
    return target.isInteger(1) || (source.isInteger(64) && narrow(target));
  }
  return false;
}
} // namespace

void legalizeHostArith(ModuleOp module) {
  SmallVector<Operation *> candidates;
  module.walk([&](Operation *op) {
    if (needsLegalization(op))
      candidates.push_back(op);
  });
  IRRewriter rewriter(module.getContext());
  for (Operation *op : candidates) {
    rewriter.setInsertionPoint(op);
    if (auto shift = dyn_cast<arith::ShRUIOp>(op))
      (void)legalizeShift(rewriter, shift);
    else if (auto compare = dyn_cast<arith::CmpFOp>(op))
      (void)legalizeFloatCompare(rewriter, compare);
    else if (isa<arith::DivUIOp, arith::RemUIOp>(op))
      (void)legalizeDivision(rewriter, op);
    else
      (void)legalizeCast(rewriter, op);
  }
}
} // namespace vrc
