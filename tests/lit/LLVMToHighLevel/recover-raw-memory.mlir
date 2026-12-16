// RUN: %vrc-opt --vrc-raise-llvm-raw-memory %s | %FileCheck %s --implicit-check-not='llvm.alloca' --implicit-check-not='llvm.getelementptr' --implicit-check-not='llvm.load' --implicit-check-not='llvm.store' --implicit-check-not='llvm.call' --implicit-check-not='llvm.mlir.global' --implicit-check-not='llvm.mlir.addressof' --implicit-check-not='builtin.unrealized_conversion_cast'

// CHECK-DAG: arith.constant 4 : i32
// CHECK-DAG: udonhl.alloca
// CHECK-DAG: udonhl.ptr_add
// CHECK-DAG: udonhl.load
// CHECK-DAG: udonhl.store
// CHECK-DAG: call @identity
// CHECK-DAG: udonhl.global
// CHECK-DAG: storage_type = !udonhl.ptr<0>
// CHECK-DAG: udonhl.address_of @handle

module {
  llvm.mlir.global internal @handle() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %zero = llvm.mlir.zero : !llvm.ptr
    llvm.return %zero : !llvm.ptr
  }
  llvm.func internal @identity(%pointer: !llvm.ptr) -> !llvm.ptr {
    llvm.return %pointer : !llvm.ptr
  }
  llvm.func @write(%pointer: !llvm.ptr, %index: i32, %value: f32) -> f32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %slot = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %pointer, %slot {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
    %stored = llvm.load %slot {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %base = llvm.call @identity(%stored) : (!llvm.ptr) -> !llvm.ptr
    %element = llvm.getelementptr %base[%index] : (!llvm.ptr, i32) -> !llvm.ptr, f32
    llvm.store %value, %element {alignment = 4 : i64} : f32, !llvm.ptr
    %result = llvm.load %element {alignment = 4 : i64} : !llvm.ptr -> f32
    llvm.return %result : f32
  }
  llvm.func @set_handle(%pointer: !llvm.ptr) -> !llvm.ptr {
    %address = llvm.mlir.addressof @handle : !llvm.ptr
    llvm.store %pointer, %address {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
    %result = llvm.load %address {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    llvm.return %result : !llvm.ptr
  }
}
