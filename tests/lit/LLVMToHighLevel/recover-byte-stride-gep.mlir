// RUN: %vrc-opt --vrc-raise-llvm-memory %s | %FileCheck %s --implicit-check-not='llvm.alloca' --implicit-check-not='llvm.getelementptr' --implicit-check-not='llvm.load' --implicit-check-not='llvm.store'

// CHECK-DAG: memref<4xi32>
// CHECK-DAG: memref<2xi64>
// CHECK-DAG: memref.store
// CHECK-DAG: memref.load

module {
  llvm.func @byte_stride_gep() -> i64 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %i32_value = llvm.mlir.constant(7 : i32) : i32
    %i32_storage = llvm.alloca %one x !llvm.array<4 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %i32_element = llvm.getelementptr %i32_storage[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<4 x i8>
    llvm.store %i32_value, %i32_element {alignment = 4 : i64} : i32, !llvm.ptr
    %i32_result = llvm.load %i32_element {alignment = 4 : i64} : !llvm.ptr -> i32
    %i64_value = llvm.mlir.constant(9 : i64) : i64
    %i64_storage = llvm.alloca %one x !llvm.array<2 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %i64_element = llvm.getelementptr %i64_storage[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<8 x i8>
    llvm.store %i64_value, %i64_element {alignment = 8 : i64} : i64, !llvm.ptr
    %i64_result = llvm.load %i64_element {alignment = 8 : i64} : !llvm.ptr -> i64
    llvm.return %i64_result : i64
  }
}
