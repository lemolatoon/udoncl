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

bool needsLegalization(Operation *op) {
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
    else
      (void)legalizeCast(rewriter, op);
  }
}
} // namespace vrc
