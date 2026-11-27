// RUN: %vrc-opt --vrc-lower-host-to-udonhl %s | %FileCheck %s

// Udon divides SystemInt64 values only as signed values. The unsigned
// quotient of i64 values comes from signed operations (Hacker's Delight,
// 9-3): a divisor of 2^63 or more, negative as a signed value, gives the
// quotient 1 when the dividend is not below it and 0 otherwise. A smaller
// divisor divides the halved dividend, which is non-negative, as a signed
// value; the doubled quotient is at most one below the exact quotient, and
// one comparison of the remainder corrects it. Both quotients are computed
// and selected: the signed division by a negative divisor cannot overflow,
// and a zero divisor is undefined for the unsigned division too.

// CHECK-LABEL: func.func @quotient(
// CHECK-DAG: %[[ZERO:.+]] = arith.constant 0 : i64
// CHECK-DAG: %[[ONE:.+]] = arith.constant 1 : i64
// CHECK-DAG: %[[MAX:.+]] = arith.constant 9223372036854775807 : i64
// CHECK: %[[SHIFTED:.+]] = arith.shrsi %arg0, %[[ONE]] : i64
// CHECK-NEXT: %[[HALF:.+]] = arith.andi %[[SHIFTED]], %[[MAX]] : i64
// CHECK-NEXT: %[[HALF_QUOTIENT:.+]] = arith.divsi %[[HALF]], %arg1 : i64
// CHECK-NEXT: %[[ESTIMATE:.+]] = arith.shli %[[HALF_QUOTIENT]], %[[ONE]] : i64
// CHECK-NEXT: %[[PRODUCT:.+]] = arith.muli %[[ESTIMATE]], %arg1 : i64
// CHECK-NEXT: %[[REMAINDER:.+]] = arith.subi %arg0, %[[PRODUCT]] : i64
// CHECK-NEXT: %[[SHORT:.+]] = arith.cmpi uge, %[[REMAINDER]], %arg1 : i64
// CHECK-NEXT: %[[CORRECTION:.+]] = arith.select %[[SHORT]], %[[ONE]], %[[ZERO]] : i64
// CHECK-NEXT: %[[SMALL:.+]] = arith.addi %[[ESTIMATE]], %[[CORRECTION]] : i64
// CHECK-NEXT: %[[ABOVE:.+]] = arith.cmpi uge, %arg0, %arg1 : i64
// CHECK-NEXT: %[[LARGE:.+]] = arith.select %[[ABOVE]], %[[ONE]], %[[ZERO]] : i64
// CHECK-NEXT: %[[NEGATIVE:.+]] = arith.cmpi slt, %arg1, %[[ZERO]] : i64
// CHECK-NEXT: %[[QUOTIENT:.+]] = arith.select %[[NEGATIVE]], %[[LARGE]], %[[SMALL]] : i64
// CHECK-NEXT: return %[[QUOTIENT]]
func.func @quotient(%dividend: i64, %divisor: i64) -> i64 {
  %quotient = arith.divui %dividend, %divisor : i64
  return %quotient : i64
}

// The remainder is the dividend minus the product of the quotient.
// CHECK-LABEL: func.func @remainder(
// CHECK: arith.cmpi slt
// CHECK-NEXT: %[[QUOTIENT:.+]] = arith.select
// CHECK-NEXT: %[[PRODUCT:.+]] = arith.muli %[[QUOTIENT]], %arg1 : i64
// CHECK-NEXT: %[[REMAINDER:.+]] = arith.subi %arg0, %[[PRODUCT]] : i64
// CHECK-NEXT: return %[[REMAINDER]]
func.func @remainder(%dividend: i64, %divisor: i64) -> i64 {
  %remainder = arith.remui %dividend, %divisor : i64
  return %remainder : i64
}

// A constant divisor below 2^63 needs only the halved division.
// CHECK-LABEL: func.func @small_constant(
// CHECK-NOT: arith.cmpi slt
// CHECK: arith.divsi %{{.+}}, %[[DIVISOR:.+]] : i64
// CHECK: %[[SMALL:.+]] = arith.addi
// CHECK-NEXT: return %[[SMALL]]
func.func @small_constant(%dividend: i64) -> i64 {
  %divisor = arith.constant 127773 : i64
  %quotient = arith.divui %dividend, %divisor : i64
  return %quotient : i64
}

// A constant divisor of 2^63 or more needs only the comparison.
// CHECK-LABEL: func.func @large_constant(
// CHECK-NOT: arith.divsi
// CHECK: %[[ABOVE:.+]] = arith.cmpi uge, %arg0, %{{.+}} : i64
// CHECK-NEXT: %[[LARGE:.+]] = arith.select %[[ABOVE]], %{{.+}}, %{{.+}} : i64
// CHECK-NEXT: return %[[LARGE]]
func.func @large_constant(%dividend: i64) -> i64 {
  %divisor = arith.constant -2 : i64
  %quotient = arith.divui %dividend, %divisor : i64
  return %quotient : i64
}

// The Udon lowering divides unsigned i32 values itself.
// CHECK-LABEL: func.func @word(
// CHECK-NEXT: arith.divui %arg0, %arg1 : i32
// CHECK-NEXT: arith.remui %arg0, %arg1 : i32
func.func @word(%dividend: i32, %divisor: i32) -> i32 {
  %quotient = arith.divui %dividend, %divisor : i32
  %remainder = arith.remui %dividend, %divisor : i32
  %sum = arith.addi %quotient, %remainder : i32
  return %sum : i32
}
