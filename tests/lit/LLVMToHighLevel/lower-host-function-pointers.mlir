// RUN: %vrc-opt --split-input-file --vrc-lower-host-function-pointers %s | %FileCheck %s
// RUN: %vrc-opt --split-input-file --vrc-lower-host-function-pointers %s | %FileCheck %s --check-prefix=ADDRESS

// Every function whose address the program takes gets an id from 1, in
// module order, and each of its addresses becomes `inttoptr` of the id,
// also in global initializers (a constant table, a structure field). An
// indirect call becomes a call of the dispatcher of its signature and its
// candidates, with the id as the first argument: a switch with a direct call
// of each candidate, whose default is undefined behavior. A function of
// another signature is not a candidate, and a call with one candidate is a
// direct call. A function only called through its constant address is a
// direct call and gets no id. Comparisons see the ids.

// CHECK-LABEL: llvm.func @twice(
// CHECK-SAME: attributes {vrc.function_id = 1 : i32}
// CHECK-LABEL: llvm.func @thrice(
// CHECK-SAME: attributes {vrc.function_id = 2 : i32}
// CHECK-LABEL: llvm.func @add(
// CHECK-SAME: attributes {vrc.function_id = 3 : i32}
// CHECK-LABEL: llvm.func @direct_only(%arg0: i32) -> i32 {
// ADDRESS-NOT: llvm.mlir.addressof @twice
// ADDRESS-NOT: llvm.mlir.addressof @thrice
// ADDRESS-NOT: llvm.mlir.addressof @add
// ADDRESS-NOT: llvm.mlir.addressof @direct_only

// CHECK-LABEL: llvm.mlir.global internal constant @table()
// CHECK-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-DAG: %[[TWICE:.+]] = llvm.inttoptr %[[ONE]] : i32 to !llvm.ptr
// CHECK-DAG: llvm.insertvalue %[[TWICE]], %{{.+}}[0] : !llvm.array<2 x ptr>
// CHECK-DAG: %[[TWO:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-DAG: %[[THRICE:.+]] = llvm.inttoptr %[[TWO]] : i32 to !llvm.ptr
// CHECK-DAG: llvm.insertvalue %[[THRICE]], %{{.+}}[1] : !llvm.array<2 x ptr>
// CHECK: llvm.return

// CHECK-LABEL: llvm.mlir.global internal @ops()
// CHECK: %[[THREE:.+]] = llvm.mlir.constant(3 : i32) : i32
// CHECK-NEXT: %[[ADD:.+]] = llvm.inttoptr %[[THREE]] : i32 to !llvm.ptr
// CHECK: llvm.insertvalue %[[ADD]], %{{.+}}[0] : !llvm.struct<"struct.ops", (ptr, i32)>

// CHECK-LABEL: llvm.func @call_table(
// CHECK-SAME: %[[I:[^:]+]]: i32, %[[X:[^:]+]]: i32) -> i32
// CHECK: %[[F:.+]] = llvm.load %{{.+}} {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT: %[[ID:.+]] = llvm.ptrtoint %[[F]] : !llvm.ptr to i32
// CHECK-NEXT: %[[R:.+]] = llvm.call @__udoncl_indirect_call_0(%[[ID]], %[[X]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.return %[[R]] : i32

// CHECK-LABEL: llvm.func @call_ops(
// CHECK-SAME: %[[A:[^:]+]]: i32, %[[B:[^:]+]]: i32) -> i32
// CHECK: %[[R:.+]] = llvm.call @add(%[[A]], %[[B]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.return %[[R]] : i32

// CHECK-LABEL: llvm.func @call_constant(
// CHECK-SAME: %[[X:[^:]+]]: i32) -> i32
// CHECK-NEXT: %[[R:.+]] = llvm.call @direct_only(%[[X]]) : (i32) -> i32
// CHECK-NEXT: llvm.return %[[R]] : i32

// CHECK-LABEL: llvm.func @compare(
// CHECK-SAME: %[[P:[^:]+]]: !llvm.ptr) -> i1
// CHECK: %[[TWO:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: %[[THRICE:.+]] = llvm.inttoptr %[[TWO]] : i32 to !llvm.ptr
// CHECK-NEXT: %[[EQ:.+]] = llvm.icmp "eq" %[[P]], %[[THRICE]] : !llvm.ptr
// CHECK-NEXT: llvm.return %[[EQ]] : i1

// CHECK-LABEL: llvm.func internal @__udoncl_indirect_call_0(
// CHECK-SAME: %[[ID:[^:]+]]: i32, %[[X:[^:]+]]: i32) -> i32
// CHECK-SAME: attributes {vrc.indirect_call_dispatch}
// CHECK-NEXT: llvm.switch %[[ID]] : i32, ^[[UNREACHABLE:.+]] [
// CHECK-NEXT: 1: ^[[TWICE:[^,]+]],
// CHECK-NEXT: 2: ^[[THRICE:[^ ]+]]
// CHECK-NEXT: ]
// CHECK-NEXT: ^[[TWICE]]:
// CHECK-NEXT: %[[R1:.+]] = llvm.call @twice(%[[X]]) : (i32) -> i32
// CHECK-NEXT: llvm.return %[[R1]] : i32
// CHECK-NEXT: ^[[THRICE]]:
// CHECK-NEXT: %[[R2:.+]] = llvm.call @thrice(%[[X]]) : (i32) -> i32
// CHECK-NEXT: llvm.return %[[R2]] : i32
// CHECK-NEXT: ^[[UNREACHABLE]]:
// CHECK-NEXT: llvm.unreachable
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @twice(%x: i32) -> i32 {
    %0 = llvm.add %x, %x : i32
    llvm.return %0 : i32
  }
  llvm.func @thrice(%x: i32) -> i32 {
    %0 = llvm.add %x, %x : i32
    %1 = llvm.add %0, %x : i32
    llvm.return %1 : i32
  }
  llvm.func @add(%a: i32, %b: i32) -> i32 {
    %0 = llvm.add %a, %b : i32
    llvm.return %0 : i32
  }
  llvm.func @direct_only(%x: i32) -> i32 {
    llvm.return %x : i32
  }
  llvm.mlir.global internal constant @table() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<2 x ptr> {
    %0 = llvm.mlir.undef : !llvm.array<2 x ptr>
    %1 = llvm.mlir.addressof @twice : !llvm.ptr
    %2 = llvm.insertvalue %1, %0[0] : !llvm.array<2 x ptr>
    %3 = llvm.mlir.addressof @thrice : !llvm.ptr
    %4 = llvm.insertvalue %3, %2[1] : !llvm.array<2 x ptr>
    llvm.return %4 : !llvm.array<2 x ptr>
  }
  llvm.mlir.global internal @ops() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.struct<"struct.ops", (ptr, i32)> {
    %0 = llvm.mlir.undef : !llvm.struct<"struct.ops", (ptr, i32)>
    %1 = llvm.mlir.addressof @add : !llvm.ptr
    %2 = llvm.insertvalue %1, %0[0] : !llvm.struct<"struct.ops", (ptr, i32)>
    %3 = llvm.mlir.constant(7 : i32) : i32
    %4 = llvm.insertvalue %3, %2[1] : !llvm.struct<"struct.ops", (ptr, i32)>
    llvm.return %4 : !llvm.struct<"struct.ops", (ptr, i32)>
  }
  llvm.func @call_table(%i: i32, %x: i32) -> i32 {
    %t = llvm.mlir.addressof @table : !llvm.ptr
    %p = llvm.getelementptr inbounds %t[0, %i] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<2 x ptr>
    %f = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @call_ops(%a: i32, %b: i32) -> i32 {
    %o = llvm.mlir.addressof @ops : !llvm.ptr
    %f = llvm.load %o {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%a, %b) : !llvm.ptr, (i32, i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @call_constant(%x: i32) -> i32 {
    %f = llvm.mlir.addressof @direct_only : !llvm.ptr
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @compare(%p: !llvm.ptr) -> i1 {
    %f = llvm.mlir.addressof @thrice : !llvm.ptr
    %eq = llvm.icmp "eq" %p, %f : !llvm.ptr
    llvm.return %eq : i1
  }
}

// -----

// A call through a pointer that no function of its signature can be (it is
// only ever null) is undefined behavior: it is removed, and a result is zero.

// CHECK-LABEL: llvm.func @guarded(
// CHECK-NOT: llvm.call
// CHECK: llvm.return
// CHECK-LABEL: llvm.func @unguarded(
// CHECK-NOT: llvm.call
// CHECK: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.return %[[ZERO]] : i32
// CHECK-NOT: __udoncl_indirect_call
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @guarded(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %set = llvm.icmp "ne" %p, %null : !llvm.ptr
    llvm.cond_br %set, ^call, ^done
  ^call:
    llvm.call %p() : !llvm.ptr, () -> ()
    llvm.br ^done
  ^done:
    llvm.return
  }
  llvm.func @unguarded(%p: !llvm.ptr, %x: i32) -> i32 {
    %r = llvm.call %p(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
}
