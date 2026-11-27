// RUN: %vrc-opt --vrc-lower-host-to-udonhl %s | %FileCheck %s

// Udon has only the arithmetic right shift of SystemInt64, which fills with
// the sign bit. The logical shift clears the copies of the sign bit.

// A constant amount fixes the mask.
// CHECK-LABEL: func.func @constant_amount(
// CHECK-DAG: %[[AMOUNT:.+]] = arith.constant 33 : i64
// CHECK-DAG: %[[MASK:.+]] = arith.constant 2147483647 : i64
// CHECK: %[[SHIFTED:.+]] = arith.shrsi %arg0, %[[AMOUNT]] : i64
// CHECK-NEXT: %[[RESULT:.+]] = arith.andi %[[SHIFTED]], %[[MASK]] : i64
// CHECK-NEXT: return %[[RESULT]]
func.func @constant_amount(%value: i64) -> i64 {
  %amount = arith.constant 33 : i64
  %shifted = arith.shrui %value, %amount : i64
  return %shifted : i64
}

// CHECK-LABEL: func.func @zero_amount(
// CHECK-NEXT: arith.constant
// CHECK-NEXT: return %arg0
func.func @zero_amount(%value: i64) -> i64 {
  %amount = arith.constant 0 : i64
  %shifted = arith.shrui %value, %amount : i64
  return %shifted : i64
}

// Otherwise the mask is the complement of the sign bit shifted
// arithmetically by the amount and then left by one, which also holds for a
// zero amount.
// CHECK-LABEL: func.func @variable_amount(
// CHECK-DAG: %[[SIGN:.+]] = arith.constant -9223372036854775808 : i64
// CHECK-DAG: %[[ONE:.+]] = arith.constant 1 : i64
// CHECK-DAG: %[[ONES:.+]] = arith.constant -1 : i64
// CHECK-DAG: %[[SHIFTED:.+]] = arith.shrsi %arg0, %arg1 : i64
// CHECK-DAG: %[[COPIES:.+]] = arith.shrsi %[[SIGN]], %arg1 : i64
// CHECK: %[[HIGH:.+]] = arith.shli %[[COPIES]], %[[ONE]] : i64
// CHECK-NEXT: %[[MASK:.+]] = arith.xori %[[HIGH]], %[[ONES]] : i64
// CHECK-NEXT: %[[RESULT:.+]] = arith.andi %[[SHIFTED]], %[[MASK]] : i64
// CHECK-NEXT: return %[[RESULT]]
func.func @variable_amount(%value: i64, %amount: i64) -> i64 {
  %shifted = arith.shrui %value, %amount : i64
  return %shifted : i64
}

// The Udon lowering handles the i32 logical shift itself.
// CHECK-LABEL: func.func @word(
// CHECK-NEXT: arith.shrui %arg0, %arg1 : i32
func.func @word(%value: i32, %amount: i32) -> i32 {
  %shifted = arith.shrui %value, %amount : i32
  return %shifted : i32
}
