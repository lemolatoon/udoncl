// RUN: %vrc-opt --vrc-lower-host-to-udonhl %s | %FileCheck %s

// Clang turns `a > b ? a : b` of signed chars and shorts into
// llvm.smax.i8/i16, which become arith.maxsi and arith.minsi. The Udon
// lowering has the signed extrema of i32 values only, so an i8 or i16 one
// becomes a signed comparison, which is widened to i32 like the other
// narrow comparisons, and a select of the narrow operands, as the unsigned
// extrema are.

// CHECK-LABEL: func.func @maximum_signed_byte(
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[LHS:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[MASK2:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD2:.+]] = arith.extui %arg1 : i8 to i32
// CHECK-NEXT: %[[LOW2:.+]] = arith.andi %[[WORD2]], %[[MASK2]] : i32
// CHECK-NEXT: %[[SIGN2:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED2:.+]] = arith.xori %[[LOW2]], %[[SIGN2]] : i32
// CHECK-NEXT: %[[RHS:.+]] = arith.subi %[[FLIPPED2]], %[[SIGN2]] : i32
// CHECK-NEXT: %[[GREATER:.+]] = arith.cmpi sgt, %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.select %[[GREATER]], %arg0, %arg1 : i8
// CHECK-NEXT: return %[[RESULT]]
func.func @maximum_signed_byte(%lhs: i8, %rhs: i8) -> i8 {
  %maximum = arith.maxsi %lhs, %rhs : i8
  return %maximum : i8
}

// Loaded values need no mask, and the select of two of them is held
// zero-extended, so its zero extension stays.
// CHECK-LABEL: func.func @minimum_loaded_halves(
// CHECK: %[[LHS_HALF:.+]] = "udonhl.load"
// CHECK-NEXT: %[[RHS_HALF:.+]] = "udonhl.load"
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[LHS_HALF]] : i16 to i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 32768 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[WORD]], %[[SIGN]] : i32
// CHECK-NEXT: %[[LHS:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[WORD2:.+]] = arith.extui %[[RHS_HALF]] : i16 to i32
// CHECK-NEXT: %[[SIGN2:.+]] = arith.constant 32768 : i32
// CHECK-NEXT: %[[FLIPPED2:.+]] = arith.xori %[[WORD2]], %[[SIGN2]] : i32
// CHECK-NEXT: %[[RHS:.+]] = arith.subi %[[FLIPPED2]], %[[SIGN2]] : i32
// CHECK-NEXT: %[[LESS:.+]] = arith.cmpi slt, %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: %[[MINIMUM:.+]] = arith.select %[[LESS]], %[[LHS_HALF]], %[[RHS_HALF]] : i16
// CHECK-NEXT: %[[RESULT:.+]] = arith.extui %[[MINIMUM]] : i16 to i32
// CHECK-NEXT: return %[[RESULT]]
func.func @minimum_loaded_halves(%pointer: !udonhl.ptr<0>) -> i32 {
  %lhs = "udonhl.load"(%pointer) <{alignment = 2 : i64}> : (!udonhl.ptr<0>) -> i16
  %rhs = "udonhl.load"(%pointer) <{alignment = 2 : i64}> : (!udonhl.ptr<0>) -> i16
  %minimum = arith.minsi %lhs, %rhs : i16
  %word = arith.extui %minimum : i16 to i32
  return %word : i32
}

// The Udon lowering has the i32 signed extrema.
// CHECK-LABEL: func.func @maximum_signed_word(
// CHECK-NEXT: %[[RESULT:.+]] = arith.maxsi %arg0, %arg1 : i32
// CHECK-NEXT: return %[[RESULT]]
func.func @maximum_signed_word(%lhs: i32, %rhs: i32) -> i32 {
  %maximum = arith.maxsi %lhs, %rhs : i32
  return %maximum : i32
}
