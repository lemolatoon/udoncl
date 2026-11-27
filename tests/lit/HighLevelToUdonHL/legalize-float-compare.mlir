// RUN: %vrc-opt --vrc-lower-host-to-udonhl %s | %FileCheck %s

// The System.Single comparison externs are C# comparisons: ==, <, <=, > and
// >= are false and != is true when an operand is NaN. They are the ordered
// predicates oeq, olt, ole, ogt and oge and the unordered une. The ordered
// inequality one is false for NaN, so it is not !=; it is olt or ogt.

// CHECK-LABEL: func.func @ordered_not_equal(
// CHECK-NEXT: %[[LESS:.+]] = arith.cmpf olt, %arg0, %arg1 : f32
// CHECK-NEXT: %[[GREATER:.+]] = arith.cmpf ogt, %arg0, %arg1 : f32
// CHECK-NEXT: %[[DIFFERENT:.+]] = arith.ori %[[LESS]], %[[GREATER]] : i1
// CHECK-NEXT: return %[[DIFFERENT]]
func.func @ordered_not_equal(%lhs: f32, %rhs: f32) -> i1 {
  %different = arith.cmpf one, %lhs, %rhs : f32
  return %different : i1
}

// The predicates with a C# comparison stay.
// CHECK-LABEL: func.func @direct(
// CHECK-NEXT: arith.cmpf oeq
// CHECK-NEXT: arith.cmpf une
// CHECK-NEXT: arith.cmpf olt
// CHECK-NEXT: arith.cmpf ole
// CHECK-NEXT: arith.cmpf ogt
// CHECK-NEXT: arith.cmpf oge
// CHECK-NEXT: arith.cmpf uno
func.func @direct(%lhs: f32, %rhs: f32) -> i1 {
  %0 = arith.cmpf oeq, %lhs, %rhs : f32
  %1 = arith.cmpf une, %lhs, %rhs : f32
  %2 = arith.cmpf olt, %lhs, %rhs : f32
  %3 = arith.cmpf ole, %lhs, %rhs : f32
  %4 = arith.cmpf ogt, %lhs, %rhs : f32
  %5 = arith.cmpf oge, %lhs, %rhs : f32
  %6 = arith.cmpf uno, %lhs, %rhs : f32
  %a = arith.xori %0, %1 : i1
  %b = arith.xori %2, %3 : i1
  %c = arith.xori %4, %5 : i1
  %d = arith.xori %a, %b : i1
  %e = arith.xori %c, %6 : i1
  %f = arith.xori %d, %e : i1
  return %f : i1
}
