// RUN: %vrc-opt --vrc-raise-llvm-to-scalar %s | %FileCheck %s --implicit-check-not=' exact '

// CHECK-DAG: arith.shrui
// CHECK-DAG: arith.shrsi

module {
  llvm.func @exact_shifts(%a: i32, %b: i32) -> i32 {
    %logical = llvm.lshr exact %a, %b : i32
    %arithmetic = llvm.ashr exact %logical, %b : i32
    llvm.return %arithmetic : i32
  }
}
