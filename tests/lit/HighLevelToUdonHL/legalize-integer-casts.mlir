// RUN: %vrc-opt --vrc-lower-host-to-udonhl %s | %FileCheck %s

// The Udon scalar lowering converts between i32 and i64 and between i32 and
// the narrow integers, which the Udon heap holds as SystemInt32 values. The
// other integer casts go through i32. A narrow value widened to i32 fits in
// it, so the extension from i32 to i64 is signed for both kinds of
// extension: SystemConvert.ToInt64 is one extern.
//
// The SystemInt32 of an i8 or i16 holds the narrow value in its low bits,
// but only some values are held zero-extended (0 to 255 or 65535): a load,
// a truncation, a non-negative constant. An i8 or i16 add, sub or mul does
// not wrap, and a function argument or call result is unknown. The Udon
// lowering of an extension to i32 copies the SystemInt32 (and of an i8 sign
// extension subtracts 256 from 128 to 255), so an extension of any other
// value first masks the low bits, and a sign extension then flips and
// subtracts the sign bit. A constant becomes the extended i32 constant.

// CHECK-LABEL: func.func @zero_extend_byte(
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[WIDE:.+]] = arith.extsi %[[LOW]] : i32 to i64
// CHECK-NEXT: return %[[WIDE]]
func.func @zero_extend_byte(%value: i8) -> i64 {
  %wide = arith.extui %value : i8 to i64
  return %wide : i64
}

// CHECK-LABEL: func.func @zero_extend_bool(
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i1 to i32
// CHECK-NEXT: %[[WIDE:.+]] = arith.extsi %[[WORD]] : i32 to i64
// CHECK-NEXT: return %[[WIDE]]
func.func @zero_extend_bool(%value: i1) -> i64 {
  %wide = arith.extui %value : i1 to i64
  return %wide : i64
}

// CHECK-LABEL: func.func @sign_extend_byte(
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[WIDE:.+]] = arith.extsi %[[SIGNED]] : i32 to i64
// CHECK-NEXT: return %[[WIDE]]
func.func @sign_extend_byte(%value: i8) -> i64 {
  %wide = arith.extsi %value : i8 to i64
  return %wide : i64
}

// (unsigned char)(c + 100) for c = 200 is 44, but the SystemInt32 of the
// i8 add holds 300.
// CHECK-LABEL: func.func @zero_extend_byte_sum(
// CHECK: %[[SUM:.+]] = arith.addi %arg0, %{{.+}} : i8
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[SUM]] : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: return %[[LOW]]
func.func @zero_extend_byte_sum(%value: i8) -> i32 {
  %offset = arith.constant 100 : i8
  %sum = arith.addi %value, %offset : i8
  %word = arith.extui %sum : i8 to i32
  return %word : i32
}

// (signed char)(c * 3) for c = 200 is 88, but the SystemInt32 of the i8 mul
// holds 600.
// CHECK-LABEL: func.func @sign_extend_byte_product(
// CHECK: %[[PRODUCT:.+]] = arith.muli %arg0, %{{.+}} : i8
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 255 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[PRODUCT]] : i8 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 128 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: return %[[SIGNED]]
func.func @sign_extend_byte_product(%value: i8) -> i32 {
  %factor = arith.constant 3 : i8
  %product = arith.muli %value, %factor : i8
  %word = arith.extsi %product : i8 to i32
  return %word : i32
}

// CHECK-LABEL: func.func @zero_extend_half_difference(
// CHECK: %[[DIFFERENCE:.+]] = arith.subi %arg0, %arg1 : i16
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 65535 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[DIFFERENCE]] : i16 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[WIDE:.+]] = arith.extsi %[[LOW]] : i32 to i64
// CHECK-NEXT: return %[[WIDE]]
func.func @zero_extend_half_difference(%lhs: i16, %rhs: i16) -> i64 {
  %difference = arith.subi %lhs, %rhs : i16
  %wide = arith.extui %difference : i16 to i64
  return %wide : i64
}

// CHECK-LABEL: func.func @sign_extend_half_sum(
// CHECK: %[[SUM:.+]] = arith.addi %arg0, %arg1 : i16
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 65535 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[SUM]] : i16 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 32768 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: %[[WIDE:.+]] = arith.extsi %[[SIGNED]] : i32 to i64
// CHECK-NEXT: return %[[WIDE]]
func.func @sign_extend_half_sum(%lhs: i16, %rhs: i16) -> i64 {
  %sum = arith.addi %lhs, %rhs : i16
  %wide = arith.extsi %sum : i16 to i64
  return %wide : i64
}

// A value held zero-extended needs no mask: the zero extension of a load
// and the i8 sign extension stay; the i16 sign extension flips and
// subtracts the sign bit.
// CHECK-LABEL: func.func @extend_loaded(
// CHECK: %[[BYTE:.+]] = "udonhl.load"
// CHECK-NEXT: %[[HALF:.+]] = "udonhl.load"
// CHECK-NEXT: %[[UNSIGNED:.+]] = arith.extui %[[BYTE]] : i8 to i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.extsi %[[BYTE]] : i8 to i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[HALF]] : i16 to i32
// CHECK-NEXT: %[[WIDE:.+]] = arith.extsi %[[WORD]] : i32 to i64
// CHECK-NEXT: %[[HALF_WORD:.+]] = arith.extui %[[HALF]] : i16 to i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 32768 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[HALF_WORD]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED_HALF:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NOT: arith.andi
// CHECK: return
func.func @extend_loaded(%pointer: !udonhl.ptr<0>) -> (i32, i32, i64, i32) {
  %byte = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %half = "udonhl.load"(%pointer) <{alignment = 2 : i64}> : (!udonhl.ptr<0>) -> i16
  %unsigned = arith.extui %byte : i8 to i32
  %signed = arith.extsi %byte : i8 to i32
  %wide = arith.extui %half : i16 to i64
  %signedHalf = arith.extsi %half : i16 to i32
  return %unsigned, %signed, %wide, %signedHalf : i32, i32, i64, i32
}

// A truncation masks its low bits, so its extension stays.
// CHECK-LABEL: func.func @extend_truncated(
// CHECK-NEXT: %[[BYTE:.+]] = arith.trunci %arg0 : i32 to i8
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %[[BYTE]] : i8 to i32
// CHECK-NEXT: return %[[WORD]]
func.func @extend_truncated(%value: i32) -> i32 {
  %byte = arith.trunci %value : i32 to i8
  %word = arith.extui %byte : i8 to i32
  return %word : i32
}

// A non-negative constant is held zero-extended; a negative one is its
// signed value, so its zero extension becomes the extended constant.
// CHECK-LABEL: func.func @extend_constants(
// CHECK: %[[UNSIGNED:.+]] = arith.extui %{{.+}} : i8 to i32
// CHECK-NOT: arith.andi
// CHECK-DAG: %[[ZERO_EXTENDED:.+]] = arith.constant 255 : i32
// CHECK-DAG: %[[SIGN_EXTENDED:.+]] = arith.constant -1 : i32
// CHECK: return %[[UNSIGNED]], %[[ZERO_EXTENDED]], %[[SIGN_EXTENDED]]
func.func @extend_constants() -> (i32, i32, i32) {
  %small = arith.constant 100 : i8
  %ones = arith.constant -1 : i8
  %unsigned = arith.extui %small : i8 to i32
  %zeroExtended = arith.extui %ones : i8 to i32
  %signExtended = arith.extsi %ones : i8 to i32
  return %unsigned, %zeroExtended, %signExtended : i32, i32, i32
}

// An i16 sign extension flips and subtracts the sign bit of the masked
// value.
// CHECK-LABEL: func.func @sign_extend_half(
// CHECK-NEXT: %[[MASK:.+]] = arith.constant 65535 : i32
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i16 to i32
// CHECK-NEXT: %[[LOW:.+]] = arith.andi %[[WORD]], %[[MASK]] : i32
// CHECK-NEXT: %[[SIGN:.+]] = arith.constant 32768 : i32
// CHECK-NEXT: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %[[SIGN]] : i32
// CHECK-NEXT: %[[SIGNED:.+]] = arith.subi %[[FLIPPED]], %[[SIGN]] : i32
// CHECK-NEXT: return %[[SIGNED]]
func.func @sign_extend_half(%value: i16) -> i32 {
  %word = arith.extsi %value : i16 to i32
  return %word : i32
}

// CHECK-LABEL: func.func @sign_extend_half_wide(
// CHECK: %[[SIGNED:.+]] = arith.subi
// CHECK-NEXT: %[[WIDE:.+]] = arith.extsi %[[SIGNED]] : i32 to i64
// CHECK-NEXT: return %[[WIDE]]
func.func @sign_extend_half_wide(%value: i16) -> i64 {
  %wide = arith.extsi %value : i16 to i64
  return %wide : i64
}

// CHECK-LABEL: func.func @truncate_to_byte(
// CHECK-NEXT: %[[WORD:.+]] = arith.trunci %arg0 : i64 to i32
// CHECK-NEXT: %[[BYTE:.+]] = arith.trunci %[[WORD]] : i32 to i8
// CHECK-NEXT: return %[[BYTE]]
func.func @truncate_to_byte(%value: i64) -> i8 {
  %byte = arith.trunci %value : i64 to i8
  return %byte : i8
}

// A truncation to i1 keeps the lowest bit.
// CHECK-LABEL: func.func @truncate_to_bool(
// CHECK-DAG: %[[ONE:.+]] = arith.constant 1 : i32
// CHECK-DAG: %[[ZERO:.+]] = arith.constant 0 : i32
// CHECK: %[[BIT:.+]] = arith.andi %arg0, %[[ONE]] : i32
// CHECK-NEXT: %[[BOOL:.+]] = arith.cmpi ne, %[[BIT]], %[[ZERO]] : i32
// CHECK-NEXT: return %[[BOOL]]
func.func @truncate_to_bool(%value: i32) -> i1 {
  %bool = arith.trunci %value : i32 to i1
  return %bool : i1
}

// CHECK-LABEL: func.func @truncate_byte_to_bool(
// CHECK: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK: %[[BIT:.+]] = arith.andi %[[WORD]], %{{.+}} : i32
// CHECK-NEXT: arith.cmpi ne, %[[BIT]], %{{.+}} : i32
func.func @truncate_byte_to_bool(%value: i8) -> i1 {
  %bool = arith.trunci %value : i8 to i1
  return %bool : i1
}

// CHECK-LABEL: func.func @truncate_wide_to_bool(
// CHECK: %[[WORD:.+]] = arith.trunci %arg0 : i64 to i32
// CHECK: %[[BIT:.+]] = arith.andi %[[WORD]], %{{.+}} : i32
// CHECK-NEXT: arith.cmpi ne, %[[BIT]], %{{.+}} : i32
func.func @truncate_wide_to_bool(%value: i64) -> i1 {
  %bool = arith.trunci %value : i64 to i1
  return %bool : i1
}

// Casts the Udon lowering supports stay.
// CHECK-LABEL: func.func @supported(
// CHECK-NEXT: arith.trunci %arg0 : i32 to i8
// CHECK-NEXT: arith.extui %{{.+}} : i8 to i32
// CHECK-NEXT: arith.extsi %{{.+}} : i32 to i64
// CHECK-NEXT: arith.trunci %{{.+}} : i64 to i32
// CHECK-NEXT: arith.trunci %{{.+}} : i32 to i16
func.func @supported(%value: i32) -> i16 {
  %byte = arith.trunci %value : i32 to i8
  %word = arith.extui %byte : i8 to i32
  %wide = arith.extsi %word : i32 to i64
  %narrow = arith.trunci %wide : i64 to i32
  %half = arith.trunci %narrow : i32 to i16
  return %half : i16
}
