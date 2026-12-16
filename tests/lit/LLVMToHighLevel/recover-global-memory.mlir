// RUN: %vrc-opt --vrc-raise-llvm-memory %s | %FileCheck %s --implicit-check-not='llvm.mlir.global' --implicit-check-not='llvm.mlir.addressof' --implicit-check-not='llvm.getelementptr' --implicit-check-not='llvm.load'

// CHECK-DAG: memref.global "private" @weights : memref<2xf32>
// CHECK-DAG: memref.get_global @weights : memref<2xf32>
// CHECK-DAG: memref.load

module {
  llvm.mlir.global internal @weights(dense<[1.0, 2.0]> : tensor<2xf32>) {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<2 x f32>
  llvm.func @read_weight() -> f32 {
    %base = llvm.mlir.addressof @weights : !llvm.ptr
    %element = llvm.getelementptr %base[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x f32>
    %value = llvm.load %element {alignment = 4 : i64} : !llvm.ptr -> f32
    llvm.return %value : f32
  }
}
