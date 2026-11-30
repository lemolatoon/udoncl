// RUN: %vrc-opt --split-input-file --vrc-normalize-host-global-address-spaces %s | %FileCheck %s

// LLVM's GlobalOpt replaces a constant-size allocation that is stored to one
// global with a static `.body` global (and a `.init` flag when the global is
// compared with null). It creates the body in the default global address
// space of the data layout, 1 for SPIR, while every other C global of the Host
// is in address space 0. The body moves to address space 0, and with it every
// address computed from it: the offsets, the loads and stores through them,
// the memory intrinsics, the comparisons with null, the selects, the block
// arguments it flows into and the casts back to address space 0.

// CHECK-LABEL: llvm.mlir.global internal unnamed_addr @once.body()
// CHECK-NOT: addr_space = 1
// CHECK-SAME: !llvm.array<96 x i8>
// CHECK-LABEL: llvm.func @guarded(
// CHECK: %[[BODY:.+]] = llvm.mlir.addressof @once.body : !llvm.ptr{{$}}
// CHECK: "llvm.intr.memset"(%[[BODY]], %{{.+}}, %{{.+}}) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
// CHECK: %[[ELEMENT:.+]] = llvm.getelementptr inbounds %[[BODY]][%{{.+}}] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<12 x i8>
// CHECK: llvm.load %[[ELEMENT]] {alignment = 4 : i64} : !llvm.ptr -> i32
// CHECK: llvm.store %{{.+}}, %[[ELEMENT]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK: %[[NULL:.+]] = llvm.mlir.zero : !llvm.ptr{{$}}
// CHECK: llvm.icmp "eq" %[[ELEMENT]], %[[NULL]] : !llvm.ptr
// CHECK: %[[CHOSEN:.+]] = llvm.select %{{.+}}, %[[ELEMENT]], %[[BODY]] : i1, !llvm.ptr
// CHECK: llvm.br ^bb1(%[[CHOSEN]] : !llvm.ptr)
// CHECK: ^bb1(%[[CURSOR:.+]]: !llvm.ptr):
// CHECK-NOT: llvm.addrspacecast
// CHECK: llvm.call @consume(%[[CURSOR]]) : (!llvm.ptr) -> ()
// CHECK-NOT: !llvm.ptr<1>
module {
  llvm.mlir.global internal unnamed_addr @once.body() {addr_space = 1 : i32} : !llvm.array<96 x i8>
  llvm.func @consume(!llvm.ptr)
  llvm.func @guarded(%index: i32, %first: i1) -> i32 {
    %body = llvm.mlir.addressof @once.body : !llvm.ptr<1>
    %zero = llvm.mlir.constant(0 : i8) : i8
    %bytes = llvm.mlir.constant(96 : i64) : i64
    "llvm.intr.memset"(%body, %zero, %bytes) <{isVolatile = false}> : (!llvm.ptr<1>, i8, i64) -> ()
    %element = llvm.getelementptr inbounds %body[%index] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, !llvm.array<12 x i8>
    %value = llvm.load %element {alignment = 4 : i64} : !llvm.ptr<1> -> i32
    llvm.store %value, %element {alignment = 4 : i64} : i32, !llvm.ptr<1>
    %null = llvm.mlir.zero : !llvm.ptr<1>
    %isNull = llvm.icmp "eq" %element, %null : !llvm.ptr<1>
    %chosen = llvm.select %first, %element, %body : i1, !llvm.ptr<1>
    llvm.br ^bb1(%chosen : !llvm.ptr<1>)
  ^bb1(%cursor: !llvm.ptr<1>):
    %flat = llvm.addrspacecast %cursor : !llvm.ptr<1> to !llvm.ptr
    llvm.call @consume(%flat) : (!llvm.ptr) -> ()
    %result = llvm.zext %isNull : i1 to i32
    llvm.return %result : i32
  }
}

// -----

// What stays in its address space: a global of the llvm.metadata section,
// an external global, and a body whose address reaches an operation the pass
// does not follow (here a call that takes an address space 1 pointer).

// CHECK-LABEL: llvm.mlir.global internal @annotations()
// CHECK-SAME: addr_space = 1 : i32
// CHECK-LABEL: llvm.mlir.global external @device()
// CHECK-SAME: addr_space = 1 : i32
// CHECK-LABEL: llvm.mlir.global internal @passed.body()
// CHECK-SAME: addr_space = 1 : i32
// CHECK-LABEL: llvm.func @kept(
// CHECK: llvm.mlir.addressof @device : !llvm.ptr<1>
// CHECK: %[[PASSED:.+]] = llvm.mlir.addressof @passed.body : !llvm.ptr<1>
// CHECK: llvm.call @take(%[[PASSED]]) : (!llvm.ptr<1>) -> ()
module {
  llvm.mlir.global internal @annotations() {addr_space = 1 : i32, section = "llvm.metadata"} : !llvm.array<4 x i8>
  llvm.mlir.global external @device() {addr_space = 1 : i32} : i32
  llvm.mlir.global internal @passed.body() {addr_space = 1 : i32} : !llvm.array<8 x i8>
  llvm.func @take(!llvm.ptr<1>)
  llvm.func @kept() -> i32 {
    %device = llvm.mlir.addressof @device : !llvm.ptr<1>
    %value = llvm.load %device {alignment = 4 : i64} : !llvm.ptr<1> -> i32
    %passed = llvm.mlir.addressof @passed.body : !llvm.ptr<1>
    llvm.call @take(%passed) : (!llvm.ptr<1>) -> ()
    llvm.return %value : i32
  }
}
