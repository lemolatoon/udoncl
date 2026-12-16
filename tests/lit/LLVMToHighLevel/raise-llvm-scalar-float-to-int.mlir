// RUN: %vrc-opt --vrc-raise-llvm-to-scalar %s | %FileCheck %s --implicit-check-not='llvm.fptosi'

// CHECK-DAG: arith.fptosi

module {
  llvm.func @float_to_int(%value: f32) -> i32 {
    %result = llvm.fptosi %value : f32 to i32
    llvm.return %result : i32
  }
}
