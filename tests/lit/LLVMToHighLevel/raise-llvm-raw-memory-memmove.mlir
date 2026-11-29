// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-raise-llvm-raw-memory %s | %FileCheck %s

// llvm.intr.memmove is raised like memcpy: to udonhl.memmove, whose raw-heap
// lowering is one Buffer.BlockCopy. A 64-bit length is truncated to the
// 32-bit size_t of the Udon ABI.

// CHECK-LABEL: func.func @move(
// CHECK-SAME: %[[D:[^:]+]]: !udonhl.ptr<0>, %[[S:[^:]+]]: !udonhl.ptr<0>, %[[N:[^:]+]]: i32, %[[W:[^:]+]]: i64)
// CHECK: "udonhl.memmove"(%[[D]], %[[S]], %[[N]]) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
// CHECK: %[[T:.+]] = arith.trunci %[[W]] : i64 to i32
// CHECK: "udonhl.memmove"(%[[D]], %[[S]], %[[T]]) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
// CHECK-NOT: llvm.intr.memmove
module {
  llvm.func @move(%d: !llvm.ptr, %s: !llvm.ptr, %n: i32, %w: i64) {
    "llvm.intr.memmove"(%d, %s, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
    "llvm.intr.memmove"(%d, %s, %w) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.return
  }
}

// -----

module {
  llvm.func @volatile_move(%d: !llvm.ptr, %s: !llvm.ptr, %n: i32) {
    // expected-error @+2 {{cannot recover raw memory for llvm.intr.memmove: volatile memmove is not implemented}}
    // expected-error @+1 {{failed to legalize operation 'llvm.intr.memmove'}}
    "llvm.intr.memmove"(%d, %s, %n) <{isVolatile = true}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
    llvm.return
  }
}
