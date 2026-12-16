// RUN: %vrc-opt --vrc-raise-llvm-to-scalar %s | %FileCheck %s --implicit-check-not='llvm.mlir.undef'

// CHECK-DAG: arith.constant 0 : i32

module {
  llvm.func @choose_undef() -> i32 {
    %value = llvm.mlir.undef : i32
    llvm.return %value : i32
  }
}
