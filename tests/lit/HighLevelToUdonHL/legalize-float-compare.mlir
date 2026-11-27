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

// An unordered predicate is the negation of the ordered one it complements:
// ult is not oge, ule is not ogt, ugt is not ole and uge is not olt.
// CHECK-LABEL: func.func @unordered_order(
// CHECK-DAG: %[[NOT_ULT:.+]] = arith.cmpf oge, %arg0, %arg1 : f32
// CHECK-DAG: %[[NOT_ULE:.+]] = arith.cmpf ogt, %arg0, %arg1 : f32
// CHECK-DAG: %[[NOT_UGT:.+]] = arith.cmpf ole, %arg0, %arg1 : f32
// CHECK-DAG: %[[NOT_UGE:.+]] = arith.cmpf olt, %arg0, %arg1 : f32
// CHECK-DAG: %[[ULT:.+]] = arith.xori %[[NOT_ULT]], %{{.+}} : i1
// CHECK-DAG: %[[ULE:.+]] = arith.xori %[[NOT_ULE]], %{{.+}} : i1
// CHECK-DAG: %[[UGT:.+]] = arith.xori %[[NOT_UGT]], %{{.+}} : i1
// CHECK-DAG: %[[UGE:.+]] = arith.xori %[[NOT_UGE]], %{{.+}} : i1
// CHECK-NOT: arith.cmpf u
// CHECK: return
func.func @unordered_order(%lhs: f32, %rhs: f32) -> i1 {
  %0 = arith.cmpf ult, %lhs, %rhs : f32
  %1 = arith.cmpf ule, %lhs, %rhs : f32
  %2 = arith.cmpf ugt, %lhs, %rhs : f32
  %3 = arith.cmpf uge, %lhs, %rhs : f32
  %a = arith.andi %0, %1 : i1
  %b = arith.andi %2, %3 : i1
  %c = arith.andi %a, %b : i1
  return %c : i1
}

// ueq is uno or oeq, and ord is not uno.
// CHECK-LABEL: func.func @unordered_equal(
// CHECK-NEXT: %[[UNORDERED:.+]] = arith.cmpf uno, %arg0, %arg1 : f32
// CHECK-NEXT: %[[EQUAL:.+]] = arith.cmpf oeq, %arg0, %arg1 : f32
// CHECK-NEXT: %[[UEQ:.+]] = arith.ori %[[UNORDERED]], %[[EQUAL]] : i1
// CHECK: return %[[UEQ]]
func.func @unordered_equal(%lhs: f32, %rhs: f32) -> i1 {
  %equal = arith.cmpf ueq, %lhs, %rhs : f32
  return %equal : i1
}

// CHECK-LABEL: func.func @ordered(
// CHECK-DAG: %[[TRUE:.+]] = arith.constant true
// CHECK-DAG: %[[UNORDERED:.+]] = arith.cmpf uno, %arg0, %arg1 : f32
// CHECK: %[[ORDERED:.+]] = arith.xori %[[UNORDERED]], %[[TRUE]] : i1
// CHECK-NEXT: return %[[ORDERED]]
func.func @ordered(%lhs: f32, %rhs: f32) -> i1 {
  %ordered = arith.cmpf ord, %lhs, %rhs : f32
  return %ordered : i1
}

// The constant predicates are constants.
// CHECK-LABEL: func.func @constant_predicates(
// CHECK-DAG: %[[TRUE:.+]] = arith.constant true
// CHECK-DAG: %[[FALSE:.+]] = arith.constant false
// CHECK-NOT: arith.cmpf
// CHECK: arith.xori %[[TRUE]], %[[FALSE]] : i1
func.func @constant_predicates(%lhs: f32, %rhs: f32) -> i1 {
  %always = arith.cmpf true, %lhs, %rhs : f32
  %never = arith.cmpf false, %lhs, %rhs : f32
  %result = arith.xori %always, %never : i1
  return %result : i1
}
