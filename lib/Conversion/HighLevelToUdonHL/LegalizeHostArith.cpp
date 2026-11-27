#include "LegalizeHostArith.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"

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

bool byteOrHalf(Type type) { return type.isInteger(8) || type.isInteger(16); }

/// An arithmetic right shift, signed division or signed remainder of i8 or
/// i16 values. The SystemInt32 externs see the SystemInt32 the Udon heap
/// holds, which is not the sign-extended value.
bool isSignedNarrowArithmetic(Operation *op) {
  return isa<arith::ShRSIOp, arith::DivSIOp, arith::RemSIOp>(op) &&
         byteOrHalf(op->getResult(0).getType());
}

/// A logical right shift, unsigned division or unsigned remainder of i8 or
/// i16 values, which the Udon lowering has only for i32 (and i64) values.
bool isUnsignedNarrowArithmetic(Operation *op) {
  return isa<arith::ShRUIOp, arith::DivUIOp, arith::RemUIOp>(op) &&
         byteOrHalf(op->getResult(0).getType());
}

/// The i8 and i16 values that the Udon heap holds as their zero-extended
/// value: a SystemInt32 from 0 to 255 (65535). A raw load assembles its
/// bytes and a truncation masks its low bits, as does every cast between i8
/// and i16 once legalized. A constant is its signed value, so a
/// non-negative one is. An AND with such a value, an OR, XOR or select of
/// two, and a block argument that only such values reach are too, as is an
/// i8/i16 right shift, division or remainder, signed or unsigned, which is
/// legalized to a truncation of the i32 operation. An add, sub or mul does
/// not wrap, and a function argument or call result is unknown, so those
/// are not.
class ZeroExtendedNarrowValues {
public:
  bool contains(Value value) { return holds(value, 0); }

private:
  static constexpr unsigned maxDepth = 8;

  bool holds(Value value, unsigned depth) {
    if (!byteOrHalf(value.getType()))
      return false;
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      Region *region = argument.getOwner()->getParent();
      if (!region)
        return false;
      if (!solved.contains(region))
        solve(*region);
      return arguments.lookup(argument);
    }
    llvm::APInt constantValue;
    if (matchPattern(value, m_ConstantInt(&constantValue)))
      return constantValue.isNonNegative();
    Operation *definition = value.getDefiningOp();
    if (isa<udonhl::LoadOp, arith::TruncIOp>(definition) ||
        isSignedNarrowArithmetic(definition) ||
        isUnsignedNarrowArithmetic(definition))
      return true;
    if (isa<arith::ExtUIOp, arith::ExtSIOp>(definition))
      return byteOrHalf(definition->getOperand(0).getType());
    if (depth == maxDepth)
      return false;
    if (auto bitAnd = dyn_cast<arith::AndIOp>(definition))
      return holds(bitAnd.getLhs(), depth + 1) ||
             holds(bitAnd.getRhs(), depth + 1);
    if (isa<arith::OrIOp, arith::XOrIOp>(definition))
      return holds(definition->getOperand(0), depth + 1) &&
             holds(definition->getOperand(1), depth + 1);
    if (auto select = dyn_cast<arith::SelectOp>(definition))
      return holds(select.getTrueValue(), depth + 1) &&
             holds(select.getFalseValue(), depth + 1);
    return false;
  }

  /// Whether every value that a branch passes to `argument` is held
  /// zero-extended, under the current assumption about the arguments.
  bool reachedByZeroExtended(BlockArgument argument) {
    Block *block = argument.getOwner();
    for (auto predecessor = block->pred_begin();
         predecessor != block->pred_end(); ++predecessor) {
      auto branch =
          dyn_cast<BranchOpInterface>((*predecessor)->getTerminator());
      if (!branch)
        return false;
      SuccessorOperands operands =
          branch.getSuccessorOperands(predecessor.getSuccessorIndex());
      Value incoming = operands[argument.getArgNumber()];
      if (!incoming || !holds(incoming, 0))
        return false;
    }
    return true;
  }

  /// The greatest fixpoint over the narrow block arguments of `region`:
  /// each one other than an entry argument starts zero-extended and stops
  /// being so once a value that is not reaches it.
  void solve(Region &region) {
    solved.insert(&region);
    SmallVector<BlockArgument> candidates;
    for (Block &block : region)
      for (BlockArgument argument : block.getArguments()) {
        if (!byteOrHalf(argument.getType()))
          continue;
        bool entry = block.isEntryBlock();
        arguments[argument] = !entry;
        if (!entry)
          candidates.push_back(argument);
      }
    bool changed = true;
    while (changed) {
      changed = false;
      for (BlockArgument argument : candidates)
        if (arguments[argument] && !reachedByZeroExtended(argument)) {
          arguments[argument] = false;
          changed = true;
        }
    }
  }

  llvm::SmallPtrSet<Region *, 4> solved;
  llvm::DenseMap<Value, bool> arguments;
};

/// The zero-extended i32 value of an i8 or i16. The Udon heap holds a narrow
/// value as a SystemInt32 whose low bits are the value: a load gives the
/// zero-extended value, but a constant is its signed value and an add, sub
/// or mul does not wrap. Masking the low bits gives the zero-extended value
/// of every one of them; a value held zero-extended needs no mask.
Value zeroExtendNarrow(OpBuilder &builder, Location location, Value value,
                       ZeroExtendedNarrowValues &zeroExtended) {
  unsigned width = value.getType().getIntOrFloatBitWidth();
  Type word = builder.getI32Type();
  llvm::APInt constantValue;
  if (matchPattern(value, m_ConstantInt(&constantValue)))
    return constant(builder, location, word,
                    static_cast<int64_t>(constantValue.getZExtValue()));
  if (zeroExtended.contains(value))
    return arith::ExtUIOp::create(builder, location, word, value);
  Value mask = constant(builder, location, word, (int64_t{1} << width) - 1);
  Value extended = arith::ExtUIOp::create(builder, location, word, value);
  return arith::AndIOp::create(builder, location, extended, mask);
}

/// The sign-extended i32 value of an i8 or i16: the zero-extended value with
/// its sign bit flipped, minus the sign bit.
Value signExtendNarrow(OpBuilder &builder, Location location, Value value,
                       ZeroExtendedNarrowValues &zeroExtended) {
  unsigned width = value.getType().getIntOrFloatBitWidth();
  Type word = builder.getI32Type();
  llvm::APInt constantValue;
  if (matchPattern(value, m_ConstantInt(&constantValue)))
    return constant(builder, location, word, constantValue.getSExtValue());
  Value low = zeroExtendNarrow(builder, location, value, zeroExtended);
  Value sign = constant(builder, location, word, int64_t{1} << (width - 1));
  Value flipped = arith::XOrIOp::create(builder, location, low, sign);
  return arith::SubIOp::create(builder, location, flipped, sign);
}

bool isSignedPredicate(arith::CmpIPredicate predicate) {
  switch (predicate) {
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::sge:
    return true;
  default:
    return false;
  }
}

/// Comparisons of i8 and i16 compare the operands extended to i32: the Udon
/// lowering compares the SystemInt32 values it holds, which need not be the
/// narrow values (and lowers unsigned predicates of i32 and i64 only). An
/// equality of two values held zero-extended stays.
LogicalResult legalizeNarrowCompare(RewriterBase &rewriter,
                                    arith::CmpIOp compare,
                                    ZeroExtendedNarrowValues &zeroExtended) {
  Location location = compare.getLoc();
  arith::CmpIPredicate predicate = compare.getPredicate();
  if ((predicate == arith::CmpIPredicate::eq ||
       predicate == arith::CmpIPredicate::ne) &&
      zeroExtended.contains(compare.getLhs()) &&
      zeroExtended.contains(compare.getRhs()))
    return success();
  bool isSigned = isSignedPredicate(predicate);
  auto extend = [&](Value value) {
    return isSigned ? signExtendNarrow(rewriter, location, value, zeroExtended)
                    : zeroExtendNarrow(rewriter, location, value, zeroExtended);
  };
  Value lhs = extend(compare.getLhs());
  Value rhs = extend(compare.getRhs());
  rewriter.replaceOpWithNewOp<arith::CmpIOp>(compare, compare.getPredicate(),
                                             lhs, rhs);
  return success();
}

/// An arithmetic right shift, signed division or signed remainder of i8 or
/// i16 values operates on the operands sign-extended to i32 and truncates
/// the result, which masks its low bits. The shift amount is unsigned, so it
/// is zero-extended; an amount of the width or more is poison. The extended
/// operands cannot overflow the i32 division: the i8 -128 / -1 (i16
/// -32768 / -1), which is poison, is the truncated 128 (32768), and a zero
/// divisor, which is undefined, throws as for i32.
LogicalResult
legalizeSignedNarrowArithmetic(RewriterBase &rewriter, Operation *op,
                               ZeroExtendedNarrowValues &zeroExtended) {
  Location location = op->getLoc();
  Value lhs =
      signExtendNarrow(rewriter, location, op->getOperand(0), zeroExtended);
  Value rhs = op->getOperand(1);
  Value result;
  if (isa<arith::ShRSIOp>(op)) {
    rhs = zeroExtendNarrow(rewriter, location, rhs, zeroExtended);
    result = arith::ShRSIOp::create(rewriter, location, lhs, rhs);
  } else if (isa<arith::DivSIOp>(op)) {
    rhs = signExtendNarrow(rewriter, location, rhs, zeroExtended);
    result = arith::DivSIOp::create(rewriter, location, lhs, rhs);
  } else {
    rhs = signExtendNarrow(rewriter, location, rhs, zeroExtended);
    result = arith::RemSIOp::create(rewriter, location, lhs, rhs);
  }
  rewriter.replaceOpWithNewOp<arith::TruncIOp>(op, op->getResult(0).getType(),
                                               result);
  return success();
}

/// A logical right shift, unsigned division or unsigned remainder of i8 or
/// i16 values operates on the operands zero-extended to i32 and truncates
/// the result. The zero-extended operands are non-negative i32 values, so
/// the arithmetic shift and the signed division and remainder, which are
/// SystemInt32 externs, give the unsigned results; the Udon lowering of the
/// unsigned i32 division goes through SystemInt64 and SystemUInt32 values.
/// An amount of the width or more is poison and a zero divisor undefined.
LogicalResult
legalizeUnsignedNarrowArithmetic(RewriterBase &rewriter, Operation *op,
                                 ZeroExtendedNarrowValues &zeroExtended) {
  Location location = op->getLoc();
  Value lhs =
      zeroExtendNarrow(rewriter, location, op->getOperand(0), zeroExtended);
  Value rhs =
      zeroExtendNarrow(rewriter, location, op->getOperand(1), zeroExtended);
  Value result;
  if (isa<arith::ShRUIOp>(op))
    result = arith::ShRSIOp::create(rewriter, location, lhs, rhs);
  else if (isa<arith::DivUIOp>(op))
    result = arith::DivSIOp::create(rewriter, location, lhs, rhs);
  else
    result = arith::RemSIOp::create(rewriter, location, lhs, rhs);
  rewriter.replaceOpWithNewOp<arith::TruncIOp>(op, op->getResult(0).getType(),
                                               result);
  return success();
}

/// Whether the Udon lowering of the extension of the narrow `value` to i32
/// is exact. It copies the SystemInt32 of an i8 or i16 for a zero extension
/// and subtracts 256 from one of 128 to 255 for an i8 sign extension, so it
/// is exact for a value held zero-extended. It has no i16 sign extension.
/// An i1 is held as 0 or 1.
bool extendsExactly(Value value, bool isSigned,
                    ZeroExtendedNarrowValues &zeroExtended) {
  Type type = value.getType();
  if (type.isInteger(1))
    return true;
  if (isSigned && type.isInteger(16))
    return false;
  return zeroExtended.contains(value);
}

/// Integer casts. The Udon lowering converts between i32 and i64 and between
/// i32 and i1, i8 and i16 (other than an i16 sign extension), which the Udon
/// heap holds as SystemInt32 values. The other casts go through i32. An
/// extension of an i8 or i16 the heap may not hold zero-extended (an add,
/// sub or mul does not wrap) masks its low bits first.
LogicalResult legalizeCast(RewriterBase &rewriter, Operation *op,
                           ZeroExtendedNarrowValues &zeroExtended) {
  Location location = op->getLoc();
  Type word = rewriter.getI32Type();
  Value input = op->getOperand(0);
  Type source = input.getType();
  Type target = op->getResult(0).getType();
  if (byteOrHalf(source) && byteOrHalf(target)) {
    // Between i8 and i16 through i32; the truncation to the target masks
    // its low bits.
    Value value;
    if (isa<arith::ExtUIOp>(op))
      value = zeroExtendNarrow(rewriter, location, input, zeroExtended);
    else if (isa<arith::ExtSIOp>(op))
      value = signExtendNarrow(rewriter, location, input, zeroExtended);
    else if (isa<arith::TruncIOp>(op))
      value = arith::ExtUIOp::create(rewriter, location, word, input);
    else
      return failure();
    rewriter.replaceOpWithNewOp<arith::TruncIOp>(op, target, value);
    return success();
  }
  if (isa<arith::ExtUIOp, arith::ExtSIOp>(op)) {
    bool isSigned = isa<arith::ExtSIOp>(op);
    if (!narrow(source) || !(target.isInteger(32) || target.isInteger(64)))
      return failure();
    bool exact = extendsExactly(input, isSigned, zeroExtended);
    if (exact && target.isInteger(32))
      return success();
    Value extended;
    if (exact)
      extended = isSigned
                     ? arith::ExtSIOp::create(rewriter, location, word, input)
                           .getResult()
                     : arith::ExtUIOp::create(rewriter, location, word, input)
                           .getResult();
    else
      extended =
          isSigned ? signExtendNarrow(rewriter, location, input, zeroExtended)
                   : zeroExtendNarrow(rewriter, location, input, zeroExtended);
    // A narrow value extended to i32 fits in it, so the extension to i64 is
    // signed for both kinds: SystemConvert.ToInt64 is one extern.
    if (target.isInteger(64))
      extended = arith::ExtSIOp::create(rewriter, location, target, extended);
    rewriter.replaceOp(op, extended);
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
  if (isUnsignedNarrowArithmetic(op))
    return true;
  if (isa<arith::DivUIOp, arith::RemUIOp>(op))
    return op->getResult(0).getType().isInteger(64);
  if (auto shift = dyn_cast<arith::ShRUIOp>(op))
    return shift.getType().isInteger(64);
  if (auto compare = dyn_cast<arith::CmpIOp>(op))
    return byteOrHalf(compare.getLhs().getType());
  if (isSignedNarrowArithmetic(op))
    return true;
  if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp>(op) &&
      byteOrHalf(op->getOperand(0).getType()) &&
      byteOrHalf(op->getResult(0).getType()))
    return true;
  if (isa<arith::ExtUIOp, arith::ExtSIOp>(op)) {
    Type source = op->getOperand(0).getType();
    Type target = op->getResult(0).getType();
    return (narrow(source) && target.isInteger(64)) ||
           (byteOrHalf(source) && target.isInteger(32));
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
  ZeroExtendedNarrowValues zeroExtended;
  for (Operation *op : candidates) {
    rewriter.setInsertionPoint(op);
    if (isUnsignedNarrowArithmetic(op))
      (void)legalizeUnsignedNarrowArithmetic(rewriter, op, zeroExtended);
    else if (auto shift = dyn_cast<arith::ShRUIOp>(op))
      (void)legalizeShift(rewriter, shift);
    else if (auto compare = dyn_cast<arith::CmpFOp>(op))
      (void)legalizeFloatCompare(rewriter, compare);
    else if (auto compare = dyn_cast<arith::CmpIOp>(op))
      (void)legalizeNarrowCompare(rewriter, compare, zeroExtended);
    else if (isSignedNarrowArithmetic(op))
      (void)legalizeSignedNarrowArithmetic(rewriter, op, zeroExtended);
    else if (isa<arith::DivUIOp, arith::RemUIOp>(op))
      (void)legalizeDivision(rewriter, op);
    else
      (void)legalizeCast(rewriter, op, zeroExtended);
  }
}
} // namespace vrc
