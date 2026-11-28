// RUN: %vrc-opt --split-input-file --vrc-expand-scalar-intrinsics %s | %FileCheck %s

// Clang uses llvm.umul.with.overflow for checked allocation-size arithmetic.
// Its structure result cannot cross the scalar Host recovery, so the
// product and the overflow bit are computed from the zero-extended operands
// in i64.

// CHECK-LABEL: llvm.func @unsigned_multiply_word(
// CHECK-SAME: %[[LHS:[^:]+]]: i32, %[[RHS:[^:]+]]: i32)
// CHECK-NOT: umul.with.overflow
// CHECK-DAG: %[[WIDE_LHS:.+]] = llvm.zext %[[LHS]] : i32 to i64
// CHECK-DAG: %[[WIDE_RHS:.+]] = llvm.zext %[[RHS]] : i32 to i64
// CHECK: %[[WIDE:.+]] = llvm.mul %[[WIDE_LHS]], %[[WIDE_RHS]] : i64
// CHECK-NEXT: %[[PRODUCT:.+]] = llvm.trunc %[[WIDE]] : i64 to i32
// CHECK-NEXT: %[[MAXIMUM:.+]] = llvm.mlir.constant(4294967295 : i64) : i64
// CHECK-NEXT: %[[OVERFLOW:.+]] = llvm.icmp "ugt" %[[WIDE]], %[[MAXIMUM]] : i64
// CHECK-NOT: llvm.extractvalue
// CHECK: llvm.select %[[OVERFLOW]], %{{.+}}, %[[PRODUCT]] : i1, i32
llvm.func @unsigned_multiply_word(%lhs: i32, %rhs: i32) -> i32 {
  %pair = "llvm.intr.umul.with.overflow"(%lhs, %rhs) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %product = llvm.extractvalue %pair[0] : !llvm.struct<(i32, i1)>
  %overflow = llvm.extractvalue %pair[1] : !llvm.struct<(i32, i1)>
  %zero = llvm.mlir.constant(0 : i32) : i32
  %result = llvm.select %overflow, %zero, %product : i1, i32
  llvm.return %result : i32
}

// -----

// An unsigned sum wraps exactly when it is below an operand, and a
// difference when the subtrahend is above the minuend.

// CHECK-LABEL: llvm.func @unsigned_add_sub(
// CHECK-SAME: %[[LHS:[^:]+]]: i64, %[[RHS:[^:]+]]: i64)
// CHECK: %[[SUM:.+]] = llvm.add %[[LHS]], %[[RHS]] : i64
// CHECK-NEXT: %[[CARRY:.+]] = llvm.icmp "ult" %[[SUM]], %[[LHS]] : i64
// CHECK-NEXT: %[[DIFFERENCE:.+]] = llvm.sub %[[LHS]], %[[RHS]] : i64
// CHECK-NEXT: %[[BORROW:.+]] = llvm.icmp "ult" %[[LHS]], %[[RHS]] : i64
// CHECK-NEXT: %[[EITHER:.+]] = llvm.or %[[CARRY]], %[[BORROW]] : i1
// CHECK-NEXT: %[[BOTH:.+]] = llvm.xor %[[SUM]], %[[DIFFERENCE]] : i64
llvm.func @unsigned_add_sub(%lhs: i64, %rhs: i64) -> i64 {
  %sum_pair = "llvm.intr.uadd.with.overflow"(%lhs, %rhs) : (i64, i64) -> !llvm.struct<(i64, i1)>
  %sum = llvm.extractvalue %sum_pair[0] : !llvm.struct<(i64, i1)>
  %carry = llvm.extractvalue %sum_pair[1] : !llvm.struct<(i64, i1)>
  %difference_pair = "llvm.intr.usub.with.overflow"(%lhs, %rhs) : (i64, i64) -> !llvm.struct<(i64, i1)>
  %difference = llvm.extractvalue %difference_pair[0] : !llvm.struct<(i64, i1)>
  %borrow = llvm.extractvalue %difference_pair[1] : !llvm.struct<(i64, i1)>
  %either = llvm.or %carry, %borrow : i1
  %both = llvm.xor %sum, %difference : i64
  %zero = llvm.mlir.constant(0 : i64) : i64
  %result = llvm.select %either, %zero, %both : i1, i64
  llvm.return %result : i64
}

// -----

// A signed sum overflows when both operands have the sign the sum lacks,
// and a difference when the operands differ in sign and the minuend and
// the difference do.

// CHECK-LABEL: llvm.func @signed_add_sub(
// CHECK-SAME: %[[LHS:[^:]+]]: i32, %[[RHS:[^:]+]]: i32)
// CHECK: %[[SUM:.+]] = llvm.add %[[LHS]], %[[RHS]] : i32
// CHECK-DAG: %[[LHS_FLIP:.+]] = llvm.xor %[[LHS]], %[[SUM]] : i32
// CHECK-DAG: %[[RHS_FLIP:.+]] = llvm.xor %[[RHS]], %[[SUM]] : i32
// CHECK: %[[SUM_FLIPS:.+]] = llvm.and %[[LHS_FLIP]], %[[RHS_FLIP]] : i32
// CHECK: %[[SUM_OVERFLOW:.+]] = llvm.icmp "slt" %[[SUM_FLIPS]], %{{.+}} : i32
// CHECK: %[[DIFFERENCE:.+]] = llvm.sub %[[LHS]], %[[RHS]] : i32
// CHECK-DAG: %[[SIGNS:.+]] = llvm.xor %[[LHS]], %[[RHS]] : i32
// CHECK-DAG: %[[DIFFERENCE_FLIP:.+]] = llvm.xor %[[LHS]], %[[DIFFERENCE]] : i32
// CHECK: %[[DIFFERENCE_FLIPS:.+]] = llvm.and %[[SIGNS]], %[[DIFFERENCE_FLIP]] : i32
// CHECK: %[[DIFFERENCE_OVERFLOW:.+]] = llvm.icmp "slt" %[[DIFFERENCE_FLIPS]], %{{.+}} : i32
// CHECK: llvm.or %[[SUM_OVERFLOW]], %[[DIFFERENCE_OVERFLOW]] : i1
llvm.func @signed_add_sub(%lhs: i32, %rhs: i32) -> i32 {
  %sum_pair = "llvm.intr.sadd.with.overflow"(%lhs, %rhs) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %sum = llvm.extractvalue %sum_pair[0] : !llvm.struct<(i32, i1)>
  %sum_overflow = llvm.extractvalue %sum_pair[1] : !llvm.struct<(i32, i1)>
  %difference_pair = "llvm.intr.ssub.with.overflow"(%lhs, %rhs) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %difference = llvm.extractvalue %difference_pair[0] : !llvm.struct<(i32, i1)>
  %difference_overflow = llvm.extractvalue %difference_pair[1] : !llvm.struct<(i32, i1)>
  %either = llvm.or %sum_overflow, %difference_overflow : i1
  %both = llvm.xor %sum, %difference : i32
  %zero = llvm.mlir.constant(0 : i32) : i32
  %result = llvm.select %either, %zero, %both : i1, i32
  llvm.return %result : i32
}

// -----

// The signed i32 product is exact in i64; it overflows when the exact
// product differs from the sign-extended wrapped one.

// CHECK-LABEL: llvm.func @signed_multiply_word(
// CHECK-SAME: %[[LHS:[^:]+]]: i32, %[[RHS:[^:]+]]: i32)
// CHECK-DAG: %[[WIDE_LHS:.+]] = llvm.sext %[[LHS]] : i32 to i64
// CHECK-DAG: %[[WIDE_RHS:.+]] = llvm.sext %[[RHS]] : i32 to i64
// CHECK: %[[WIDE:.+]] = llvm.mul %[[WIDE_LHS]], %[[WIDE_RHS]] : i64
// CHECK-NEXT: %[[PRODUCT:.+]] = llvm.trunc %[[WIDE]] : i64 to i32
// CHECK-NEXT: %[[WRAPPED:.+]] = llvm.sext %[[PRODUCT]] : i32 to i64
// CHECK-NEXT: %[[OVERFLOW:.+]] = llvm.icmp "ne" %[[WIDE]], %[[WRAPPED]] : i64
// CHECK: llvm.select %[[OVERFLOW]], %{{.+}}, %[[PRODUCT]] : i1, i32
llvm.func @signed_multiply_word(%lhs: i32, %rhs: i32) -> i32 {
  %pair = "llvm.intr.smul.with.overflow"(%lhs, %rhs) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %product = llvm.extractvalue %pair[0] : !llvm.struct<(i32, i1)>
  %overflow = llvm.extractvalue %pair[1] : !llvm.struct<(i32, i1)>
  %zero = llvm.mlir.constant(0 : i32) : i32
  %result = llvm.select %overflow, %zero, %product : i1, i32
  llvm.return %result : i32
}

// -----

// There is no wider integer for an i64 product. The wrapped product
// overflowed exactly when the multiplier is not zero and the product divided
// by it is not the multiplicand; a zero multiplier is replaced by one in the
// division, which would otherwise be undefined.

// CHECK-LABEL: llvm.func @unsigned_multiply_wide(
// CHECK-SAME: %[[LHS:[^:]+]]: i64, %[[RHS:[^:]+]]: i64)
// CHECK-DAG: %[[ZERO:.+]] = llvm.mlir.constant(0 : i64) : i64
// CHECK-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: %[[PRODUCT:.+]] = llvm.mul %[[LHS]], %[[RHS]] : i64
// CHECK-NEXT: %[[IS_ZERO:.+]] = llvm.icmp "eq" %[[RHS]], %[[ZERO]] : i64
// CHECK-NEXT: %[[DIVISOR:.+]] = llvm.select %[[IS_ZERO]], %[[ONE]], %[[RHS]] : i1, i64
// CHECK-NEXT: %[[QUOTIENT:.+]] = llvm.udiv %[[PRODUCT]], %[[DIVISOR]] : i64
// CHECK-NEXT: %[[CHANGED:.+]] = llvm.icmp "ne" %[[QUOTIENT]], %[[LHS]] : i64
// CHECK-NEXT: %[[NONZERO:.+]] = llvm.icmp "ne" %[[RHS]], %[[ZERO]] : i64
// CHECK-NEXT: %[[OVERFLOW:.+]] = llvm.and %[[NONZERO]], %[[CHANGED]] : i1
// CHECK: llvm.select %[[OVERFLOW]], %{{.+}}, %[[PRODUCT]] : i1, i64
llvm.func @unsigned_multiply_wide(%lhs: i64, %rhs: i64) -> i64 {
  %pair = "llvm.intr.umul.with.overflow"(%lhs, %rhs) : (i64, i64) -> !llvm.struct<(i64, i1)>
  %product = llvm.extractvalue %pair[0] : !llvm.struct<(i64, i1)>
  %overflow = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
  %zero = llvm.mlir.constant(0 : i64) : i64
  %result = llvm.select %overflow, %zero, %product : i1, i64
  llvm.return %result : i64
}

// -----

// The signed i64 product has no expansion yet; it keeps the intrinsic,
// which the scalar recovery then rejects.

// CHECK-LABEL: llvm.func @signed_multiply_wide(
// CHECK: "llvm.intr.smul.with.overflow"
llvm.func @signed_multiply_wide(%lhs: i64, %rhs: i64) -> i64 {
  %pair = "llvm.intr.smul.with.overflow"(%lhs, %rhs) : (i64, i64) -> !llvm.struct<(i64, i1)>
  %product = llvm.extractvalue %pair[0] : !llvm.struct<(i64, i1)>
  llvm.return %product : i64
}

// -----

// A structure with another user keeps the intrinsic, which the scalar
// recovery then rejects.

// CHECK-LABEL: llvm.func @escaping_structure(
// CHECK: "llvm.intr.umul.with.overflow"
llvm.func @escaping_structure(%lhs: i32, %rhs: i32) -> !llvm.struct<(i32, i1)> {
  %pair = "llvm.intr.umul.with.overflow"(%lhs, %rhs) : (i32, i32) -> !llvm.struct<(i32, i1)>
  llvm.return %pair : !llvm.struct<(i32, i1)>
}

// -----

// Clang emits llvm.abs for abs, labs and llabs and for `x < 0 ? -x : x`. The
// negation of the minimum wraps to itself, which refines the poison result
// that is_int_min_poison allows.

// CHECK-LABEL: llvm.func @absolute(
// CHECK-SAME: %[[WORD:[^:]+]]: i32, %[[WIDE:[^:]+]]: i64)
// CHECK-NOT: llvm.intr.abs
// CHECK: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[NEGATIVE:.+]] = llvm.icmp "slt" %[[WORD]], %[[ZERO]] : i32
// CHECK-NEXT: %[[NEGATED:.+]] = llvm.sub %[[ZERO]], %[[WORD]] : i32
// CHECK-NEXT: %[[MAGNITUDE:.+]] = llvm.select %[[NEGATIVE]], %[[NEGATED]], %[[WORD]] : i1, i32
// CHECK: %[[WIDE_ZERO:.+]] = llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: %[[WIDE_NEGATIVE:.+]] = llvm.icmp "slt" %[[WIDE]], %[[WIDE_ZERO]] : i64
// CHECK-NEXT: %[[WIDE_NEGATED:.+]] = llvm.sub %[[WIDE_ZERO]], %[[WIDE]] : i64
// CHECK-NEXT: %[[WIDE_MAGNITUDE:.+]] = llvm.select %[[WIDE_NEGATIVE]], %[[WIDE_NEGATED]], %[[WIDE]] : i1, i64
// CHECK-NEXT: llvm.trunc %[[WIDE_MAGNITUDE]] : i64 to i32
llvm.func @absolute(%word: i32, %wide: i64) -> i32 {
  %magnitude = "llvm.intr.abs"(%word) <{is_int_min_poison = true}> : (i32) -> i32
  %wide_magnitude = "llvm.intr.abs"(%wide) <{is_int_min_poison = false}> : (i64) -> i64
  %narrow = llvm.trunc %wide_magnitude : i64 to i32
  %sum = llvm.add %magnitude, %narrow : i32
  llvm.return %sum : i32
}

// -----

// Clang emits llvm.usub.sat for `n ? n - 1 : 0` and `a > b ? a - b : 0`,
// and llvm.uadd.sat for a sum clamped to the maximum: the wrapped result,
// replaced by 0 when the subtrahend is above the minuend, or by all ones when
// the sum is below an operand.

// CHECK-LABEL: llvm.func @saturating(
// CHECK-SAME: %[[A:[^:]+]]: i32, %[[B:[^:]+]]: i32, %[[C:[^:]+]]: i64, %[[D:[^:]+]]: i64)
// CHECK-NOT: .sat
// CHECK: %[[DIFFERENCE:.+]] = llvm.sub %[[A]], %[[B]] : i32
// CHECK-NEXT: %[[BORROW:.+]] = llvm.icmp "ult" %[[A]], %[[B]] : i32
// CHECK-NEXT: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[FLOOR:.+]] = llvm.select %[[BORROW]], %[[ZERO]], %[[DIFFERENCE]] : i1, i32
// CHECK-NEXT: %[[SUM:.+]] = llvm.add %[[C]], %[[D]] : i64
// CHECK-NEXT: %[[CARRY:.+]] = llvm.icmp "ult" %[[SUM]], %[[C]] : i64
// CHECK-NEXT: %[[ONES:.+]] = llvm.mlir.constant(-1 : i64) : i64
// CHECK-NEXT: %[[CEILING:.+]] = llvm.select %[[CARRY]], %[[ONES]], %[[SUM]] : i1, i64
// CHECK-NEXT: llvm.trunc %[[CEILING]] : i64 to i32
llvm.func @saturating(%a: i32, %b: i32, %c: i64, %d: i64) -> i32 {
  %floor = llvm.intr.usub.sat(%a, %b) : (i32, i32) -> i32
  %ceiling = llvm.intr.uadd.sat(%c, %d) : (i64, i64) -> i64
  %narrow = llvm.trunc %ceiling : i64 to i32
  %sum = llvm.add %floor, %narrow : i32
  llvm.return %sum : i32
}

// -----

// Clang folds the three-way comparison of a comparator, `(a > b) - (a < b)`,
// into llvm.scmp (signed operands) or llvm.ucmp (unsigned ones), with any
// operand width (i8 and i16 for char and short, i32, i64) and the width of
// the C result (i8, i32, i64): the difference of the two comparisons,
// each zero-extended to the result.

// CHECK-LABEL: llvm.func @three_way(
// CHECK-SAME: %[[A:[^:]+]]: i32, %[[B:[^:]+]]: i32, %[[C:[^:]+]]: i64, %[[D:[^:]+]]: i64, %[[E:[^:]+]]: i8, %[[F:[^:]+]]: i8, %[[G:[^:]+]]: i16, %[[H:[^:]+]]: i16)
// CHECK-NOT: cmp(
// CHECK: %[[GT:.+]] = llvm.icmp "sgt" %[[A]], %[[B]] : i32
// CHECK-NEXT: %[[LT:.+]] = llvm.icmp "slt" %[[A]], %[[B]] : i32
// CHECK-NEXT: %[[GT_WORD:.+]] = llvm.zext %[[GT]] : i1 to i32
// CHECK-NEXT: %[[LT_WORD:.+]] = llvm.zext %[[LT]] : i1 to i32
// CHECK-NEXT: %[[SIGNED:.+]] = llvm.sub %[[GT_WORD]], %[[LT_WORD]] : i32
// CHECK-NEXT: %[[UGT:.+]] = llvm.icmp "ugt" %[[A]], %[[B]] : i32
// CHECK-NEXT: %[[ULT:.+]] = llvm.icmp "ult" %[[A]], %[[B]] : i32
// CHECK-NEXT: %[[UGT_WORD:.+]] = llvm.zext %[[UGT]] : i1 to i32
// CHECK-NEXT: %[[ULT_WORD:.+]] = llvm.zext %[[ULT]] : i1 to i32
// CHECK-NEXT: %[[UNSIGNED:.+]] = llvm.sub %[[UGT_WORD]], %[[ULT_WORD]] : i32
// CHECK-NEXT: %[[WIDE_GT:.+]] = llvm.icmp "sgt" %[[C]], %[[D]] : i64
// CHECK-NEXT: %[[WIDE_LT:.+]] = llvm.icmp "slt" %[[C]], %[[D]] : i64
// CHECK-NEXT: llvm.zext %[[WIDE_GT]] : i1 to i32
// CHECK-NEXT: llvm.zext %[[WIDE_LT]] : i1 to i32
// CHECK-NEXT: llvm.sub
// CHECK-NEXT: %[[LONG_GT:.+]] = llvm.icmp "ugt" %[[C]], %[[D]] : i64
// CHECK-NEXT: %[[LONG_LT:.+]] = llvm.icmp "ult" %[[C]], %[[D]] : i64
// CHECK-NEXT: llvm.zext %[[LONG_GT]] : i1 to i64
// CHECK-NEXT: llvm.zext %[[LONG_LT]] : i1 to i64
// CHECK-NEXT: llvm.sub %{{.+}}, %{{.+}} : i64
// CHECK-NEXT: %[[CHAR_GT:.+]] = llvm.icmp "sgt" %[[E]], %[[F]] : i8
// CHECK-NEXT: %[[CHAR_LT:.+]] = llvm.icmp "slt" %[[E]], %[[F]] : i8
// CHECK-NEXT: llvm.zext %[[CHAR_GT]] : i1 to i32
// CHECK-NEXT: llvm.zext %[[CHAR_LT]] : i1 to i32
// CHECK-NEXT: llvm.sub
// CHECK-NEXT: %[[SHORT_GT:.+]] = llvm.icmp "ugt" %[[G]], %[[H]] : i16
// CHECK-NEXT: %[[SHORT_LT:.+]] = llvm.icmp "ult" %[[G]], %[[H]] : i16
// CHECK-NEXT: llvm.zext %[[SHORT_GT]] : i1 to i32
// CHECK-NEXT: llvm.zext %[[SHORT_LT]] : i1 to i32
// CHECK-NEXT: llvm.sub
// CHECK-NEXT: %[[BYTE_GT:.+]] = llvm.icmp "sgt" %[[A]], %[[B]] : i32
// CHECK-NEXT: %[[BYTE_LT:.+]] = llvm.icmp "slt" %[[A]], %[[B]] : i32
// CHECK-NEXT: llvm.zext %[[BYTE_GT]] : i1 to i8
// CHECK-NEXT: llvm.zext %[[BYTE_LT]] : i1 to i8
// CHECK-NEXT: llvm.sub %{{.+}}, %{{.+}} : i8
llvm.func @three_way(%a: i32, %b: i32, %c: i64, %d: i64, %e: i8, %f: i8, %g: i16, %h: i16) -> i32 {
  %signed = llvm.intr.scmp(%a, %b) : (i32, i32) -> i32
  %unsigned = llvm.intr.ucmp(%a, %b) : (i32, i32) -> i32
  %wide = llvm.intr.scmp(%c, %d) : (i64, i64) -> i32
  %long = llvm.intr.ucmp(%c, %d) : (i64, i64) -> i64
  %char = llvm.intr.scmp(%e, %f) : (i8, i8) -> i32
  %short = llvm.intr.ucmp(%g, %h) : (i16, i16) -> i32
  %byte = llvm.intr.scmp(%a, %b) : (i32, i32) -> i8
  %long_word = llvm.trunc %long : i64 to i32
  %byte_word = llvm.sext %byte : i8 to i32
  %0 = llvm.add %signed, %unsigned : i32
  %1 = llvm.add %0, %wide : i32
  %2 = llvm.add %1, %long_word : i32
  %3 = llvm.add %2, %char : i32
  %4 = llvm.add %3, %short : i32
  %5 = llvm.add %4, %byte_word : i32
  llvm.return %5 : i32
}

// -----

// Clang folds classifying comparisons of one float (isnan, isinf, isfinite,
// isnormal, fpclassify, `x != x`, ...) into llvm.is.fpclass. On an f32 it is
// a test of the bits: the magnitude bits order the classes zero,
// subnormal, normal, infinity, signaling NaN and quiet NaN, so the classes
// of a mask that hold for both signs form intervals of the magnitude, each
// one comparison; the classes of one sign also test the sign bit.

// CHECK-LABEL: llvm.func @is_nan(
// CHECK-SAME: %[[X:[^:]+]]: f32)
// CHECK-NEXT: %[[BITS:.+]] = llvm.bitcast %[[X]] : f32 to i32
// CHECK-NEXT: %[[ABS_MASK:.+]] = llvm.mlir.constant(2147483647 : i32) : i32
// CHECK-NEXT: %[[MAGNITUDE:.+]] = llvm.and %[[BITS]], %[[ABS_MASK]] : i32
// CHECK-NEXT: %[[LOW:.+]] = llvm.mlir.constant(2139095041 : i32) : i32
// CHECK-NEXT: %[[NAN:.+]] = llvm.icmp "sge" %[[MAGNITUDE]], %[[LOW]] : i32
// CHECK-NEXT: llvm.return %[[NAN]] : i1
llvm.func @is_nan(%x: f32) -> i1 {
  %nan = "llvm.intr.is.fpclass"(%x) <{bit = 3 : i32}> : (f32) -> i1
  llvm.return %nan : i1
}

// CHECK-LABEL: llvm.func @is_inf(
// CHECK: %[[MAGNITUDE:.+]] = llvm.and
// CHECK-NEXT: %[[INFINITY:.+]] = llvm.mlir.constant(2139095040 : i32) : i32
// CHECK-NEXT: %[[INF:.+]] = llvm.icmp "eq" %[[MAGNITUDE]], %[[INFINITY]] : i32
// CHECK-NEXT: llvm.return %[[INF]] : i1
llvm.func @is_inf(%x: f32) -> i1 {
  %inf = "llvm.intr.is.fpclass"(%x) <{bit = 516 : i32}> : (f32) -> i1
  llvm.return %inf : i1
}

// CHECK-LABEL: llvm.func @is_finite(
// CHECK: %[[MAGNITUDE:.+]] = llvm.and
// CHECK-NEXT: %[[HIGH:.+]] = llvm.mlir.constant(2139095039 : i32) : i32
// CHECK-NEXT: %[[FINITE:.+]] = llvm.icmp "sle" %[[MAGNITUDE]], %[[HIGH]] : i32
// CHECK-NEXT: llvm.return %[[FINITE]] : i1
llvm.func @is_finite(%x: f32) -> i1 {
  %finite = "llvm.intr.is.fpclass"(%x) <{bit = 504 : i32}> : (f32) -> i1
  llvm.return %finite : i1
}

// An inner interval is one unsigned comparison of the offset magnitude.
// CHECK-LABEL: llvm.func @is_normal(
// CHECK: %[[MAGNITUDE:.+]] = llvm.and
// CHECK-NEXT: %[[LOW:.+]] = llvm.mlir.constant(8388608 : i32) : i32
// CHECK-NEXT: %[[OFFSET:.+]] = llvm.sub %[[MAGNITUDE]], %[[LOW]] : i32
// CHECK-NEXT: %[[SIZE:.+]] = llvm.mlir.constant(2130706432 : i32) : i32
// CHECK-NEXT: %[[NORMAL:.+]] = llvm.icmp "ult" %[[OFFSET]], %[[SIZE]] : i32
// CHECK-NEXT: llvm.return %[[NORMAL]] : i1
llvm.func @is_normal(%x: f32) -> i1 {
  %normal = "llvm.intr.is.fpclass"(%x) <{bit = 264 : i32}> : (f32) -> i1
  llvm.return %normal : i1
}

// A class of one sign also tests the sign bit: -0 and +inf.
// CHECK-LABEL: llvm.func @one_sign(
// CHECK: %[[BITS:.+]] = llvm.bitcast
// CHECK: %[[MAGNITUDE:.+]] = llvm.and %[[BITS]]
// CHECK: %[[ZERO:.+]] = llvm.icmp "eq" %[[MAGNITUDE]], %{{.+}} : i32
// CHECK: %[[NEGATIVE:.+]] = llvm.icmp "slt" %[[BITS]], %{{.+}} : i32
// CHECK-NEXT: %[[NEGATIVE_ZERO:.+]] = llvm.and %[[NEGATIVE]], %[[ZERO]] : i1
// CHECK: %[[INF:.+]] = llvm.icmp "eq" %[[MAGNITUDE]], %{{.+}} : i32
// CHECK: %[[POSITIVE:.+]] = llvm.icmp "sge" %[[BITS]], %{{.+}} : i32
// CHECK-NEXT: %[[POSITIVE_INF:.+]] = llvm.and %[[POSITIVE]], %[[INF]] : i1
// CHECK-NEXT: %[[EITHER:.+]] = llvm.or %[[NEGATIVE_ZERO]], %[[POSITIVE_INF]] : i1
// CHECK-NEXT: llvm.return %[[EITHER]] : i1
llvm.func @one_sign(%x: f32) -> i1 {
  %class = "llvm.intr.is.fpclass"(%x) <{bit = 544 : i32}> : (f32) -> i1
  llvm.return %class : i1
}

// The empty and the full mask are constants.
// CHECK-LABEL: llvm.func @constant_masks(
// CHECK-NOT: is.fpclass
// CHECK-DAG: llvm.mlir.constant(false) : i1
// CHECK-DAG: llvm.mlir.constant(true) : i1
llvm.func @constant_masks(%x: f32) -> i1 {
  %none = "llvm.intr.is.fpclass"(%x) <{bit = 0 : i32}> : (f32) -> i1
  %all = "llvm.intr.is.fpclass"(%x) <{bit = 1023 : i32}> : (f32) -> i1
  %result = llvm.xor %none, %all : i1
  llvm.return %result : i1
}
