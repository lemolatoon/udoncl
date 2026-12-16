// RUN: %vrc-opt --vrc-raise-llvm-to-scalar --mlir-print-debuginfo %s | %FileCheck %s

// CHECK-DAG: arith.addi
// CHECK-DAG: loc("example.c":7:4)

module {
  llvm.func @located(%a: i32) -> i32 {
    %c = llvm.mlir.constant(1 : i32) : i32
    %r = llvm.add %a, %c overflow<nsw> : i32 loc("example.c":7:4)
    llvm.return %r : i32
  }
}
