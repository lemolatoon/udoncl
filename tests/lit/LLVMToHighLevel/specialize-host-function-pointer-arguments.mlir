// RUN: %vrc-opt --vrc-specialize-host-function-pointer-arguments %s | %FileCheck %s

// A UDONCL_NOINLINE function (vrc.no_inline) called with the address of a
// function as an argument is cloned for that address: the clone takes the
// other arguments and uses the address in place of the parameter, so its
// indirect calls become calls of a known function. Calls with the same
// addresses share a clone, a clone's own calls are specialized too, and a
// function pointer that is not a constant or a callee that is not
// UDONCL_NOINLINE is left alone.

// CHECK-LABEL: llvm.func @user(
// CHECK-SAME: %[[P:[^:]+]]: !llvm.ptr, %[[N:[^:]+]]: i32, %[[F:[^:]+]]: !llvm.ptr)
// CHECK-NEXT: %[[A:.+]] = llvm.mlir.addressof @ascending : !llvm.ptr
// CHECK-NEXT: llvm.call @sort__ascending(%[[P]], %[[N]]) : (!llvm.ptr, i32) -> ()
// CHECK-NEXT: llvm.call @sort__ascending(%[[P]], %[[N]]) : (!llvm.ptr, i32) -> ()
// CHECK-NEXT: llvm.call @sort__descending(%[[P]], %[[N]]) : (!llvm.ptr, i32) -> ()
// CHECK-NEXT: llvm.call @sort(%[[P]], %[[N]], %[[F]]) : (!llvm.ptr, i32, !llvm.ptr) -> ()
// CHECK-NEXT: llvm.call @plain(%[[A]], %[[P]]) : (!llvm.ptr, !llvm.ptr) -> i32
// CHECK-NEXT: llvm.return

// CHECK-LABEL: llvm.func internal @sort__ascending(
// CHECK-SAME: %[[BASE:[^:]+]]: !llvm.ptr, %{{[^:]+}}: i32)
// CHECK-SAME: attributes {vrc.no_inline}
// CHECK-NEXT: %[[CMP:.+]] = llvm.mlir.addressof @ascending : !llvm.ptr
// CHECK-NEXT: llvm.call %[[CMP]](%[[BASE]], %[[BASE]]) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i32
// CHECK-NEXT: llvm.call @probe__ascending(%[[BASE]]) : (!llvm.ptr) -> i32
// CHECK-LABEL: llvm.func internal @probe__ascending(
// CHECK-SAME: %[[BASE:[^:]+]]: !llvm.ptr) -> i32
// CHECK-SAME: attributes {vrc.no_inline}
// CHECK-NEXT: %[[CMP:.+]] = llvm.mlir.addressof @ascending : !llvm.ptr
// CHECK-NEXT: llvm.call %[[CMP]](%[[BASE]], %[[BASE]])
// CHECK-LABEL: llvm.func internal @sort__descending(
// CHECK: llvm.mlir.addressof @descending
// CHECK: llvm.call @probe__descending(
// CHECK-LABEL: llvm.func internal @probe__descending(
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @ascending(%a: !llvm.ptr, %b: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @descending(%a: !llvm.ptr, %b: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(-1 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @probe(%base: !llvm.ptr, %cmp: !llvm.ptr) -> i32 attributes {vrc.no_inline} {
    %r = llvm.call %cmp(%base, %base) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i32
    llvm.return %r : i32
  }
  llvm.func @sort(%base: !llvm.ptr, %n: i32, %cmp: !llvm.ptr) attributes {vrc.no_inline} {
    %r = llvm.call %cmp(%base, %base) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i32
    %s = llvm.call @probe(%base, %cmp) : (!llvm.ptr, !llvm.ptr) -> i32
    llvm.return
  }
  llvm.func @plain(%cmp: !llvm.ptr, %base: !llvm.ptr) -> i32 {
    %r = llvm.call %cmp(%base, %base) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i32
    llvm.return %r : i32
  }
  llvm.func @user(%p: !llvm.ptr, %n: i32, %f: !llvm.ptr) {
    %up = llvm.mlir.addressof @ascending : !llvm.ptr
    llvm.call @sort(%p, %n, %up) : (!llvm.ptr, i32, !llvm.ptr) -> ()
    llvm.call @sort(%p, %n, %up) : (!llvm.ptr, i32, !llvm.ptr) -> ()
    %down = llvm.mlir.addressof @descending : !llvm.ptr
    llvm.call @sort(%p, %n, %down) : (!llvm.ptr, i32, !llvm.ptr) -> ()
    llvm.call @sort(%p, %n, %f) : (!llvm.ptr, i32, !llvm.ptr) -> ()
    %r = llvm.call @plain(%up, %p) : (!llvm.ptr, !llvm.ptr) -> i32
    llvm.return
  }
}
