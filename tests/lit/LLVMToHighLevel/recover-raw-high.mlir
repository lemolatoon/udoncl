// RUN: %vrc-opt --vrc-recover-high-level %s | %FileCheck %s --implicit-check-not='{{^ +llvm.func +@}}' --implicit-check-not='llvm.return' --implicit-check-not='llvm.call ' --implicit-check-not='llvm.load ' --implicit-check-not='llvm.store ' --implicit-check-not='llvm.getelementptr '

// CHECK-DAG: func.func private @identity(%arg0: !udonhl.ptr<0>)
// CHECK-DAG: call @identity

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
