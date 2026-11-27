// RUN: %vrc-opt --vrc-lower-host-to-udonhl %s | %FileCheck %s

// The Udon scalar lowering converts between i32 and i64 and between i32 and
// the narrow integers, which the Udon heap holds as SystemInt32 values. The
// other integer casts go through i32. A narrow value widened to i32 fits in
// it, so the extension from i32 to i64 is signed for both kinds of
// extension: SystemConvert.ToInt64 is one extern.

// CHECK-LABEL: func.func @zero_extend_byte(
// CHECK-NEXT: %[[WORD:.+]] = arith.extui %arg0 : i8 to i32
// CHECK-NEXT: %[[WIDE:.+]] = arith.extsi %[[WORD]] : i32 to i64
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
// CHECK-NEXT: %[[WORD:.+]] = arith.extsi %arg0 : i8 to i32
// CHECK-NEXT: %[[WIDE:.+]] = arith.extsi %[[WORD]] : i32 to i64
// CHECK-NEXT: return %[[WIDE]]
func.func @sign_extend_byte(%value: i8) -> i64 {
  %wide = arith.extsi %value : i8 to i64
  return %wide : i64
}

// An i16 is held zero-extended. Flipping its sign bit and subtracting the
// sign bit sign-extends it.
// CHECK-LABEL: func.func @sign_extend_half(
// CHECK-DAG: %[[SIGN:.+]] = arith.constant 32768 : i32
// CHECK-DAG: %[[WORD:.+]] = arith.extui %arg0 : i16 to i32
// CHECK: %[[FLIPPED:.+]] = arith.xori %[[WORD]], %[[SIGN]] : i32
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
// CHECK-NEXT: arith.extui %arg0 : i8 to i32
// CHECK-NEXT: arith.extsi %{{.+}} : i32 to i64
// CHECK-NEXT: arith.trunci %{{.+}} : i64 to i32
// CHECK-NEXT: arith.trunci %{{.+}} : i32 to i16
func.func @supported(%value: i8) -> i16 {
  %word = arith.extui %value : i8 to i32
  %wide = arith.extsi %word : i32 to i64
  %narrow = arith.trunci %wide : i64 to i32
  %half = arith.trunci %narrow : i32 to i16
  return %half : i16
}
