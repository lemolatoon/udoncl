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
