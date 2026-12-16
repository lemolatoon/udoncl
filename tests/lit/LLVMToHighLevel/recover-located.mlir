// RUN: %vrc-opt --vrc-raise-llvm-memory --mlir-print-debuginfo %s | %FileCheck %s

// CHECK-DAG: memref.load
// CHECK-DAG: loc("memory.c":17:3)

module {
  llvm.func @located(%value: i32) -> i32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %a = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
    llvm.store %value, %a : i32, !llvm.ptr
    %result = llvm.load %a : !llvm.ptr -> i32 loc("memory.c":17:3)
    llvm.return %result : i32
  }
}
