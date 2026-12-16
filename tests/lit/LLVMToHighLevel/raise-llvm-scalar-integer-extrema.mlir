// RUN: %vrc-opt --vrc-raise-llvm-to-scalar %s | %FileCheck %s --implicit-check-not='llvm.intr.'

// CHECK-DAG: arith.minsi
// CHECK-DAG: arith.maxui

module {
  llvm.func @integer_extrema(%lhs: i32, %rhs: i32) -> i32 {
    %minimum = "llvm.intr.smin"(%lhs, %rhs) : (i32, i32) -> i32
    %maximum = "llvm.intr.umax"(%minimum, %rhs) : (i32, i32) -> i32
    llvm.return %maximum : i32
  }
}
