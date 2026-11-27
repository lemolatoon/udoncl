// RUN: %vrc-opt --vrc-lower-host-to-udonhl %s | %FileCheck %s

// The Udon heap holds an i8 or i16 value as a SystemInt32 whose low bits are
// the value: a load gives 0 to 255 (65535), a constant its signed value, and
// an add, sub or mul does not wrap. The SystemInt32 shift and division
// externs see that SystemInt32, so an arithmetic right shift, signed
// division or signed remainder of an i8 or i16 operates on the operands
// sign-extended to i32 and truncates the result back: a loaded 0x80 shifted
// right by 1 is 0xC0, not 64, and a loaded 0xFF divided by 2 is 0, not 127.
// The shift amount is unsigned, so it is zero-extended. A value held
// zero-extended (a load, a truncation) needs no mask, and a constant becomes
// the extended i32 constant. The division of the extended operands cannot
// overflow i32, and the result of the i8 -128 / -1, which is poison, is the
// truncated 128.

// CHECK-LABEL: func.func @shift_right_signed_byte(
// CHECK: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[AMOUNT:.+]] = arith.constant 1 : i32
// CHECK-NEXT: %[[SHIFTED:.+]] = arith.shrsi %[[SIGNED]], %[[AMOUNT]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[SHIFTED]] : i32 to i8
// CHECK-NEXT: return %[[RESULT]]
func.func @shift_right_signed_byte(%value: i8) -> i8 {
  %one = arith.constant 1 : i8
  %shifted = arith.shrsi %value, %one : i8
  return %shifted : i8
}

// A loaded value needs no mask; the amount is zero-extended (masked, as an
// argument) without the sign flip.
// CHECK-LABEL: func.func @shift_right_loaded_byte(
// CHECK: %[[BYTE:.+]] = "udonhl.load"
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[BYTE]] : i8 to i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[WORD]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[AMOUNT_WORD:.+]] = arith.extui %arg1 : i8 to i32
// CHECK-NEXT: %[[AMOUNT:.+]] = arith.andi %[[AMOUNT_WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SHIFTED:.+]] = arith.shrsi %[[SIGNED]], %[[AMOUNT]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[SHIFTED]] : i32 to i8
// CHECK-NEXT: return %[[RESULT]]
func.func @shift_right_loaded_byte(%pointer: !udonhl.ptr<0>, %amount: i8) -> i8 {
  %byte = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %shifted = arith.shrsi %byte, %amount : i8
  return %shifted : i8
}

// An i16 sum does not wrap, so it is masked before the sign extension.
// CHECK-LABEL: func.func @shift_right_signed_half_sum(
// CHECK: %[[SUM:.+]] = arith.addi %arg0, %arg1 : i16
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 65535 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[SUM]] : i16 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 32768 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[AMOUNT:.+]] = arith.constant 3 : i32
// CHECK-NEXT: %[[SHIFTED:.+]] = arith.shrsi %[[SIGNED]], %[[AMOUNT]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[SHIFTED]] : i32 to i16
// CHECK-NEXT: return %[[RESULT]]
func.func @shift_right_signed_half_sum(%lhs: i16, %rhs: i16) -> i16 {
  %three = arith.constant 3 : i16
  %sum = arith.addi %lhs, %rhs : i16
  %shifted = arith.shrsi %sum, %three : i16
  return %shifted : i16
}

// A negative constant divisor is its sign-extended i32 constant.
// CHECK-LABEL: func.func @divide_loaded_byte(
// CHECK: %[[BYTE:.+]] = "udonhl.load"
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[BYTE]] : i8 to i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[WORD]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[DIVISOR:.+]] = arith.constant -2 : i32
// CHECK-NEXT: %[[QUOTIENT:.+]] = arith.divsi %[[SIGNED]], %[[DIVISOR]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[QUOTIENT]] : i32 to i8
// CHECK-NEXT: return %[[RESULT]]
func.func @divide_loaded_byte(%pointer: !udonhl.ptr<0>) -> i8 {
  %divisor = arith.constant -2 : i8
  %byte = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %quotient = arith.divsi %byte, %divisor : i8
  return %quotient : i8
}

// CHECK-LABEL: func.func @divide_signed_byte(
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[DIVIDEND:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[MASK2:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD2:.+]] = arith.extui %arg1 : i8 to i32
// CHECK-NEXT: %[[LOW2:.+]] = arith.andi %[[WORD2]], %[[MASK2]] : i32
// CHECK-NEXT: %[[SIGN2:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED2:.+]] = arith.xori %[[LOW2]], %[[SIGN2]] : i32
// CHECK-NEXT: %[[DIVISOR:.+]] = arith.subi %[[FLIPPED2]], %[[SIGN2]] : i32
// CHECK-NEXT: %[[QUOTIENT:.+]] = arith.divsi %[[DIVIDEND]], %[[DIVISOR]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[QUOTIENT]] : i32 to i8
// CHECK-NEXT: return %[[RESULT]]
func.func @divide_signed_byte(%lhs: i8, %rhs: i8) -> i8 {
  %quotient = arith.divsi %lhs, %rhs : i8
  return %quotient : i8
}

// CHECK-LABEL: func.func @remainder_signed_half(
// CHECK: %[[DIVIDEND:.+]] = arith.subi %{{.+}}, %{{.+}} : i32
// CHECK: %[[DIVISOR:.+]] = arith.constant 7 : i32
// CHECK-NEXT: %[[REMAINDER:.+]] = arith.remsi %[[DIVIDEND]], %[[DIVISOR]] : i32
// CHECK-NEXT: %[[RESULT:.+]] = arith.trunci %[[REMAINDER]] : i32 to i16
// CHECK-NEXT: return %[[RESULT]]
func.func @remainder_signed_half(%pointer: !udonhl.ptr<0>) -> i16 {
  %divisor = arith.constant 7 : i16
  %half = "udonhl.load"(%pointer) <{alignment = 2 : i64}> : (!udonhl.ptr<0>) -> i16
  %remainder = arith.remsi %half, %divisor : i16
  return %remainder : i16
}

// The truncated result is held zero-extended, also before it is legalized:
// the loop argument that it reaches is extended without a mask.
// CHECK-LABEL: func.func @carried_quotient(
// CHECK: ^bb1(%[[CARRIED:.+]]: i8):
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[CARRIED]] : i8 to i32
// CHECK-NEXT: %[[BOUND:.+]] = arith.constant 4 : i32
// CHECK-NEXT: arith.cmpi ult, %[[WORD]], %[[BOUND]] : i32
// CHECK: arith.divsi %{{.+}}, %{{.+}} : i32
// CHECK-NEXT: %[[NEXT:.+]] = arith.trunci %{{.+}} : i32 to i8
// CHECK-NEXT: cf.br ^bb1(%[[NEXT]] : i8)
func.func @carried_quotient(%pointer: !udonhl.ptr<0>) -> i8 {
  %bound = arith.constant 4 : i8
  %divisor = arith.constant 3 : i8
  %first = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  cf.br ^loop(%first : i8)
^loop(%carried: i8):
  %small = arith.cmpi ult, %carried, %bound : i8
  cf.cond_br %small, ^exit, ^divide
^divide:
  %next = arith.divsi %carried, %divisor : i8
  cf.br ^loop(%next : i8)
^exit:
  return %carried : i8
}
