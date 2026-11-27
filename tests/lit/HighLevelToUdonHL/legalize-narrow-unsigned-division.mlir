// RUN: %vrc-opt --vrc-lower-host-to-udonhl %s | %FileCheck %s

// The Udon lowering shifts right logically and divides unsigned only i32
// values. A logical right shift, unsigned division or unsigned remainder of
// an i8 or i16 operates on the operands zero-extended to i32 and truncates
// the result back. The extended operands are non-negative i32 values, so
// the arithmetic shift and the signed division and remainder, which Udon
// has as SystemInt32 externs, give the unsigned results. Only an operand
// the Udon heap may hold unwrapped (an add, sub or mul, a function argument
// or call result) is masked to its low bits; a load, a truncation and a
// non-negative constant are held zero-extended, and a constant becomes the
// zero-extended i32 constant.

// CHECK-LABEL: func.func @shift_right_byte(
// CHECK: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[AMOUNT:.+]] = arith.constant 1 : i32
// CHECK-NEXT: %[[SHIFTED:.+]] = arith.shrsi %[[LOW]], %[[AMOUNT]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[SHIFTED]] : i32 to i8
// CHECK-NEXT: return %[[RESULT]]
func.func @shift_right_byte(%value: i8) -> i8 {
  %one = arith.constant 1 : i8
  %shifted = arith.shrui %value, %one : i8
  return %shifted : i8
}

// CHECK-LABEL: func.func @shift_right_loaded_half(
// CHECK: %[[HALF:.+]] = "udonhl.load"
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[HALF]] : i16 to i32
// CHECK-NEXT: %[[AMOUNT:.+]] = arith.constant 5 : i32
// CHECK-NEXT: %[[SHIFTED:.+]] = arith.shrsi %[[WORD]], %[[AMOUNT]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[SHIFTED]] : i32 to i16
// CHECK-NEXT: return %[[RESULT]]
func.func @shift_right_loaded_half(%pointer: !udonhl.ptr<0>) -> i16 {
  %five = arith.constant 5 : i16
  %half = "udonhl.load"(%pointer) <{alignment = 2 : i64}> : (!udonhl.ptr<0>) -> i16
  %shifted = arith.shrui %half, %five : i16
  return %shifted : i16
}

// CHECK-LABEL: func.func @divide_bytes(
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[DIVIDEND:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[MASK2:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD2:.+]] = arith.extui %arg1 : i8 to i32
// CHECK-NEXT: %[[DIVISOR:.+]] = arith.andi %[[WORD2]], %[[MASK2]] : i32
// CHECK-NEXT: %[[QUOTIENT:.+]] = arith.divsi %[[DIVIDEND]], %[[DIVISOR]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[QUOTIENT]] : i32 to i8
// CHECK-NEXT: return %[[RESULT]]
func.func @divide_bytes(%lhs: i8, %rhs: i8) -> i8 {
  %quotient = arith.divui %lhs, %rhs : i8
  return %quotient : i8
}

// A load and a truncation need no mask.
// CHECK-LABEL: func.func @divide_loaded_by_truncated(
// CHECK: %[[BYTE:.+]] = "udonhl.load"
// CHECK-NEXT: %[[DIVISOR_BYTE:.+]] = arith.trunci %arg1 : i32 to i8
// CHECK-NEXT: %[[DIVIDEND:.+]] = arith.extui %[[BYTE]] : i8 to i32
// CHECK-NEXT: %[[DIVISOR:.+]] = arith.extui %[[DIVISOR_BYTE]] : i8 to i32
// CHECK-NEXT: %[[QUOTIENT:.+]] = arith.divsi %[[DIVIDEND]], %[[DIVISOR]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[QUOTIENT]] : i32 to i8
// CHECK-NEXT: return %[[RESULT]]
func.func @divide_loaded_by_truncated(%pointer: !udonhl.ptr<0>, %word: i32) -> i8 {
  %byte = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %divisor = arith.trunci %word : i32 to i8
  %quotient = arith.divui %byte, %divisor : i8
  return %quotient : i8
}

// A negative constant divisor is its zero-extended value.
// CHECK-LABEL: func.func @remainder_loaded_byte(
// CHECK: %[[BYTE:.+]] = "udonhl.load"
// CHECK-NEXT: %[[DIVIDEND:.+]] = arith.extui %[[BYTE]] : i8 to i32
// CHECK-NEXT: %[[DIVISOR:.+]] = arith.constant 253 : i32
// CHECK-NEXT: %[[REMAINDER:.+]] = arith.remsi %[[DIVIDEND]], %[[DIVISOR]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[REMAINDER]] : i32 to i8
// CHECK-NEXT: return %[[RESULT]]
func.func @remainder_loaded_byte(%pointer: !udonhl.ptr<0>) -> i8 {
  %divisor = arith.constant -3 : i8
  %byte = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %remainder = arith.remui %byte, %divisor : i8
  return %remainder : i8
}

// An i16 product does not wrap, so it is masked.
// CHECK-LABEL: func.func @remainder_half_product(
// CHECK: %[[PRODUCT:.+]] = arith.muli %arg0, %arg1 : i16
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 65535 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[PRODUCT]] : i16 to i32
// CHECK-NEXT: %[[DIVIDEND:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[DIVISOR:.+]] = arith.constant 1000 : i32
// CHECK-NEXT: %[[REMAINDER:.+]] = arith.remsi %[[DIVIDEND]], %[[DIVISOR]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[REMAINDER]] : i32 to i16
// CHECK-NEXT: return %[[RESULT]]
func.func @remainder_half_product(%lhs: i16, %rhs: i16) -> i16 {
  %divisor = arith.constant 1000 : i16
  %product = arith.muli %lhs, %rhs : i16
  %remainder = arith.remui %product, %divisor : i16
  return %remainder : i16
}

// The truncated result is held zero-extended, also before it is legalized:
// the loop argument that it reaches is extended without a mask.
// CHECK-LABEL: func.func @carried_shift(
// CHECK: ^bb1(%[[CARRIED:.+]]: i8):
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[CARRIED]] : i8 to i32
// CHECK-NEXT: %[[BOUND:.+]] = arith.constant 4 : i32
// CHECK-NEXT: arith.cmpi ult, %[[WORD]], %[[BOUND]] : i32
// CHECK: %[[SHIFTED:.+]] = arith.shrsi %{{.+}}, %{{.+}} : i32
// CHECK-NEXT: %[[NEXT:.+]] = arith.trunci %[[SHIFTED]] : i32 to i8
// CHECK-NEXT: cf.br ^bb1(%[[NEXT]] : i8)
func.func @carried_shift(%pointer: !udonhl.ptr<0>) -> i8 {
  %bound = arith.constant 4 : i8
  %one = arith.constant 1 : i8
  %first = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  cf.br ^loop(%first : i8)
^loop(%carried: i8):
  %small = arith.cmpi ult, %carried, %bound : i8
  cf.cond_br %small, ^exit, ^shift
^shift:
  %next = arith.shrui %carried, %one : i8
  cf.br ^loop(%next : i8)
^exit:
  return %carried : i8
}
