// RUN: %vrc-opt --vrc-lower-host-to-udonhl %s | %FileCheck %s

// Clang narrows the range checks of zero-extended i8 and i16 loads into i8
// and i16 comparisons. The Udon heap holds an i8 or i16 value as a
// SystemInt32 whose low bits are the value: a load gives 0 to 255 (65535),
// but an i8 constant is its signed value and an i8 add, sub or mul is a
// SystemInt32 operation that does not wrap. A narrow comparison is widened
// to i32: an operand is masked to its low bits, which is its zero-extended
// value, and a signed comparison then flips and subtracts the sign bit to
// sign-extend it. A constant operand becomes the extended i32 constant. An
// operand known to be held zero-extended (a load, a truncation, a
// non-negative constant, or a block argument only such values reach) needs
// no mask, and an equality of two such operands stays.

// CHECK-LABEL: func.func @unsigned_byte_range(
// CHECK: %[[SUM:.+]] = arith.addi %arg0, %{{.+}} : i8
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[SUM]] : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[BOUND:.+]] = arith.constant 26 : i32
// CHECK-NEXT: %[[IN:.+]] = arith.cmpi ult, %[[LOW]], %[[BOUND]] : i32
// CHECK-NEXT: return %[[IN]]
func.func @unsigned_byte_range(%byte: i8) -> i1 {
  %offset = arith.constant -97 : i8
  %bound = arith.constant 26 : i8
  %index = arith.addi %byte, %offset : i8
  %in = arith.cmpi ult, %index, %bound : i8
  return %in : i1
}

// A negative constant is its zero-extended value for an unsigned predicate.
// CHECK-LABEL: func.func @unsigned_byte_constant(
// CHECK: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[BOUND:.+]] = arith.constant 192 : i32
// CHECK-NEXT: %[[ABOVE:.+]] = arith.cmpi uge, %[[LOW]], %[[BOUND]] : i32
// CHECK-NEXT: return %[[ABOVE]]
func.func @unsigned_byte_constant(%byte: i8) -> i1 {
  %bound = arith.constant -64 : i8
  %above = arith.cmpi uge, %byte, %bound : i8
  return %above : i1
}

// Equality compares the zero-extended values, so a loaded 0xC3 equals the
// constant -61.
// CHECK-LABEL: func.func @byte_equality(
// CHECK: %[[LOW:.+]] = arith.andi
// CHECK-NEXT: %[[LEAD:.+]] = arith.constant 195 : i32
// CHECK-NEXT: arith.cmpi eq, %[[LOW]], %[[LEAD]] : i32
// CHECK: arith.cmpi ne, %{{.+}}, %{{.+}} : i32
func.func @byte_equality(%byte: i8, %other: i8) -> i1 {
  %lead = arith.constant -61 : i8
  %is = arith.cmpi eq, %byte, %lead : i8
  %differs = arith.cmpi ne, %byte, %other : i8
  %both = arith.andi %is, %differs : i1
  return %both : i1
}

// CHECK-LABEL: func.func @unsigned_half(
// CHECK: %[[MASK:.+]] = arith.constant 65535 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %{{.+}} : i16 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[BOUND:.+]] = arith.constant 1024 : i32
// CHECK-NEXT: arith.cmpi ult, %[[LOW]], %[[BOUND]] : i32
func.func @unsigned_half(%unit: i16) -> i1 {
  %offset = arith.constant 9216 : i16
  %bound = arith.constant 1024 : i16
  %low = arith.addi %unit, %offset : i16
  %in = arith.cmpi ult, %low, %bound : i16
  return %in : i1
}

// A signed comparison sign-extends the masked operands.
// CHECK-LABEL: func.func @signed_byte(
// CHECK: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[BOUND:.+]] = arith.constant -10 : i32
// CHECK-NEXT: %[[LESS:.+]] = arith.cmpi slt, %[[SIGNED]], %[[BOUND]] : i32
// CHECK-NEXT: return %[[LESS]]
func.func @signed_byte(%byte: i8) -> i1 {
  %bound = arith.constant -10 : i8
  %less = arith.cmpi slt, %byte, %bound : i8
  return %less : i1
}

// CHECK-LABEL: func.func @signed_half(
// CHECK: %[[SIGN:.+]] = arith.constant 32768 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %{{.+}}, %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK: arith.cmpi sge, %{{.+}}, %{{.+}} : i32
func.func @signed_half(%lhs: i16, %rhs: i16) -> i1 {
  %result = arith.cmpi sge, %lhs, %rhs : i16
  return %result : i1
}

// Comparisons of i1, i32 and i64 stay.
// CHECK-LABEL: func.func @wide(
// CHECK-NEXT: arith.cmpi ult, %arg0, %arg1 : i32
// CHECK-NEXT: arith.cmpi slt, %arg2, %arg3 : i64
// CHECK-NEXT: arith.cmpi eq, %{{.+}}, %{{.+}} : i1
func.func @wide(%a: i32, %b: i32, %c: i64, %d: i64) -> i1 {
  %0 = arith.cmpi ult, %a, %b : i32
  %1 = arith.cmpi slt, %c, %d : i64
  %2 = arith.cmpi eq, %0, %1 : i1
  return %2 : i1
}

// Casts between i8 and i16 go through i32. A zero extension masks the low
// byte; a sign extension also flips and subtracts the sign bit; the
// truncation to i16 or i8 masks the low bits.
// CHECK-LABEL: func.func @byte_to_half(
// CHECK-NEXT: arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %{{.+}} : i32
// CHECK-NEXT: %[[HALF:.+]] = arith.trunci %[[LOW]] : i32 to i16
// CHECK-NEXT: return %[[HALF]]
func.func @byte_to_half(%byte: i8) -> i16 {
  %half = arith.extui %byte : i8 to i16
  return %half : i16
}

// CHECK-LABEL: func.func @signed_byte_to_half(
// CHECK: %[[LOW:.+]] = arith.andi
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[HALF:.+]] = arith.trunci %[[SIGNED]] : i32 to i16
// CHECK-NEXT: return %[[HALF]]
func.func @signed_byte_to_half(%byte: i8) -> i16 {
  %half = arith.extsi %byte : i8 to i16
  return %half : i16
}

// CHECK-LABEL: func.func @half_to_byte(
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i16 to i32
// CHECK-NEXT: %[[BYTE:.+]] = arith.trunci %[[WORD]] : i32 to i8
// CHECK-NEXT: return %[[BYTE]]
func.func @half_to_byte(%half: i16) -> i8 {
  %byte = arith.trunci %half : i16 to i8
  return %byte : i8
}

// A raw i8 or i16 load gives the zero-extended value already, so an
// equality of loads compares them as they are.
// CHECK-LABEL: func.func @loaded_byte_equality(
// CHECK: %[[LHS:.+]] = "udonhl.load"
// CHECK-NEXT: %[[RHS:.+]] = "udonhl.load"
// CHECK-NEXT: %[[SAME:.+]] = arith.cmpi eq, %[[LHS]], %[[RHS]] : i8
// CHECK-NEXT: return %[[SAME]]
func.func @loaded_byte_equality(%lhs: !udonhl.ptr<0>, %rhs: !udonhl.ptr<0>) -> i1 {
  %a = "udonhl.load"(%lhs) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %b = "udonhl.load"(%rhs) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %same = arith.cmpi eq, %a, %b : i8
  return %same : i1
}

// A non-negative constant is its zero-extended value too.
// CHECK-LABEL: func.func @loaded_byte_is_zero(
// CHECK: %[[ZERO:.+]] = arith.constant 0 : i8
// CHECK-NEXT: %[[BYTE:.+]] = "udonhl.load"
// CHECK-NEXT: %[[END:.+]] = arith.cmpi eq, %[[BYTE]], %[[ZERO]] : i8
// CHECK-NEXT: return %[[END]]
func.func @loaded_byte_is_zero(%pointer: !udonhl.ptr<0>) -> i1 {
  %zero = arith.constant 0 : i8
  %byte = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %end = arith.cmpi eq, %byte, %zero : i8
  return %end : i1
}

// A block argument is zero-extended when every value that reaches it is:
// here loads and the argument itself around the loop.
// CHECK-LABEL: func.func @loop_carried_byte(
// CHECK: ^bb1(%[[CARRIED:.+]]: i8):
// CHECK: %[[NEXT:.+]] = "udonhl.load"
// CHECK-NEXT: %[[SAME:.+]] = arith.cmpi ne, %[[CARRIED]], %[[NEXT]] : i8
// CHECK-NEXT: cf.cond_br %[[SAME]]
func.func @loop_carried_byte(%pointer: !udonhl.ptr<0>, %again: i1) -> i1 {
  %first = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  cf.br ^loop(%first : i8)
^loop(%carried: i8):
  %next = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %differs = arith.cmpi ne, %carried, %next : i8
  cf.cond_br %differs, ^exit, ^choose
^choose:
  cf.cond_br %again, ^loop(%carried : i8), ^loop(%next : i8)
^exit:
  return %differs : i1
}

// A block argument that an i8 add reaches is masked.
// CHECK-LABEL: func.func @loop_carried_sum(
// CHECK: ^bb1(%[[CARRIED:.+]]: i8):
// CHECK: %[[WORD:.+]] = arith.extui %[[CARRIED]] : i8 to i32
// CHECK-NEXT: arith.andi %[[WORD]], %{{.+}} : i32
// CHECK: arith.cmpi eq, %{{.+}}, %{{.+}} : i32
func.func @loop_carried_sum(%pointer: !udonhl.ptr<0>) -> i1 {
  %first = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  cf.br ^loop(%first : i8)
^loop(%carried: i8):
  %next = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %same = arith.cmpi eq, %carried, %next : i8
  %sum = arith.addi %carried, %next : i8
  cf.cond_br %same, ^exit, ^loop(%sum : i8)
^exit:
  return %same : i1
}

// An i8 add does not wrap, so it is masked even against a load; a negative
// constant is its zero-extended value.
// CHECK-LABEL: func.func @sum_equality(
// CHECK: %[[SUM:.+]] = arith.addi
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[SUM]] : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[OTHER:.+]] = arith.extui %[[BYTE:.+]] : i8 to i32
// CHECK-NEXT: arith.cmpi eq, %[[LOW]], %[[OTHER]] : i32
// CHECK: %[[LEAD:.+]] = arith.constant 195 : i32
// CHECK-NEXT: arith.cmpi eq, %[[BYTE_WORD:.+]], %[[LEAD]] : i32
func.func @sum_equality(%pointer: !udonhl.ptr<0>, %offset: i8) -> i1 {
  %lead = arith.constant -61 : i8
  %byte = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %sum = arith.addi %byte, %offset : i8
  %same = arith.cmpi eq, %sum, %byte : i8
  %is = arith.cmpi eq, %byte, %lead : i8
  %both = arith.andi %same, %is : i1
  return %both : i1
}

// A signed comparison of loads sign-extends them without masking.
// CHECK-LABEL: func.func @signed_loaded_bytes(
// CHECK: %[[LHS:.+]] = "udonhl.load"
// CHECK-NEXT: %[[RHS:.+]] = "udonhl.load"
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[LHS]] : i8 to i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[WORD]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[OTHER:.+]] = arith.extui %[[RHS]] : i8 to i32
// CHECK-NEXT: %[[OTHER_SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[OTHER_FLIPPED:.+]] = arith.xori %[[OTHER]], %[[OTHER_SIGN]] : i32
// CHECK-NEXT: %[[OTHER_SIGNED:.+]] = arith.subi %[[OTHER_FLIPPED]], %[[OTHER_SIGN]] : i32
// CHECK-NEXT: arith.cmpi slt, %[[SIGNED]], %[[OTHER_SIGNED]] : i32
func.func @signed_loaded_bytes(%lhs: !udonhl.ptr<0>, %rhs: !udonhl.ptr<0>) -> i1 {
  %a = "udonhl.load"(%lhs) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %b = "udonhl.load"(%rhs) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %less = arith.cmpi slt, %a, %b : i8
  return %less : i1
}

// An unsigned comparison of a load and a truncation widens them without
// masking: the truncation to i16 masks its low bits.
// CHECK-LABEL: func.func @unsigned_clean_half(
// CHECK: %[[UNIT:.+]] = "udonhl.load"
// CHECK-NEXT: %[[TRUNCATED:.+]] = arith.trunci %arg1 : i32 to i16
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[UNIT]] : i16 to i32
// CHECK-NEXT: %[[BOUND:.+]] = arith.extui %[[TRUNCATED]] : i16 to i32
// CHECK-NEXT: arith.cmpi ult, %[[WORD]], %[[BOUND]] : i32
func.func @unsigned_clean_half(%pointer: !udonhl.ptr<0>, %limit: i32) -> i1 {
  %unit = "udonhl.load"(%pointer) <{alignment = 2 : i64}> : (!udonhl.ptr<0>) -> i16
  %bound = arith.trunci %limit : i32 to i16
  %below = arith.cmpi ult, %unit, %bound : i16
  return %below : i1
}
