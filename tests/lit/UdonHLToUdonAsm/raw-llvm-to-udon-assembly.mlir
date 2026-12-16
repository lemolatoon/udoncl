// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-recover-high-level,vrc-lower-host-to-udonhl,vrc-lower-udonhl-to-udonasm) --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=llvm.mlir.global' '--implicit-check-not=llvm.mlir.addressof' '--implicit-check-not=llvm.load' '--implicit-check-not=llvm.store' '--implicit-check-not=udonhl.global' '--implicit-check-not=udonhl.load' '--implicit-check-not=udonhl.store' < %t

// CHECK-DAG: initial = "42"
// CHECK-DAG: SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid

module {
  llvm.mlir.global internal @counter(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.func @raw_export() -> i32 attributes {vrc.export_id = 1 : i32} {
    %address = llvm.mlir.addressof @counter : !llvm.ptr
    %value = llvm.mlir.constant(42 : i32) : i32
    llvm.store %value, %address {alignment = 4 : i64} : i32, !llvm.ptr
    %result = llvm.load %address {alignment = 4 : i64} : !llvm.ptr -> i32
    llvm.return %result : i32
  }
}
