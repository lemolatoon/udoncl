// RUN: %vrc-opt --vrc-raise-llvm-to-scalar %s | %FileCheck %s --implicit-check-not='llvm.fptoui'

// CHECK-DAG: arith.fptoui

module {
  llvm.func @float_to_uint(%value: f32) -> i32 {
    %result = llvm.fptoui %value : f32 to i32
    llvm.return %result : i32
  }
}
