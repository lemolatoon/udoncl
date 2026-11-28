// RUN: %vrc-opt --canonicalize %s | %FileCheck %s

// A raw pointer is its byte address, so the address of a pointer made from
// a constant address is that address: a function id stored as a pointer
// folds back to its constant, and a constant id then folds the dispatch
// switch. Function ids are never 0, and the null pointer keeps the
// lowering of its comparisons; other addresses are left alone.

// CHECK-LABEL: func.func @constant_id(
// CHECK-NEXT: %[[ID:.+]] = arith.constant 3 : i32
// CHECK-NEXT: return %[[ID]] : i32
func.func @constant_id() -> i32 {
  %id = arith.constant 3 : i32
  %pointer = "udonhl.inttoptr"(%id) : (i32) -> !udonhl.ptr<0>
  %result = "udonhl.ptrtoint"(%pointer) : (!udonhl.ptr<0>) -> i32
  return %result : i32
}

// The null pointer and a pointer made from a variable address stay.
// CHECK-LABEL: func.func @null(
// CHECK-NEXT: %[[ZERO:.+]] = arith.constant 0 : i32
// CHECK-NEXT: %[[NULL:.+]] = "udonhl.inttoptr"(%[[ZERO]])
// CHECK-NEXT: %[[RESULT:.+]] = "udonhl.ptrtoint"(%[[NULL]])
// CHECK-NEXT: return %[[RESULT]] : i32
func.func @null() -> i32 {
  %zero = arith.constant 0 : i32
  %pointer = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
  %result = "udonhl.ptrtoint"(%pointer) : (!udonhl.ptr<0>) -> i32
  return %result : i32
}

// CHECK-LABEL: func.func @variable(
// CHECK-NEXT: %[[POINTER:.+]] = "udonhl.inttoptr"(%{{.+}})
// CHECK-NEXT: %[[RESULT:.+]] = "udonhl.ptrtoint"(%[[POINTER]])
// CHECK-NEXT: return %[[RESULT]] : i32
func.func @variable(%address: i32) -> i32 {
  %pointer = "udonhl.inttoptr"(%address) : (i32) -> !udonhl.ptr<0>
  %result = "udonhl.ptrtoint"(%pointer) : (!udonhl.ptr<0>) -> i32
  return %result : i32
}

// The address of any other pointer stays.
// CHECK-LABEL: func.func @argument(
// CHECK-NEXT: %[[RESULT:.+]] = "udonhl.ptrtoint"(%{{.+}})
// CHECK-NEXT: return %[[RESULT]] : i32
func.func @argument(%pointer: !udonhl.ptr<0>) -> i32 {
  %result = "udonhl.ptrtoint"(%pointer) : (!udonhl.ptr<0>) -> i32
  return %result : i32
}
