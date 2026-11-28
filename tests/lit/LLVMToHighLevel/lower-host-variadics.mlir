// RUN: %vrc-opt --split-input-file --vrc-lower-host-variadics %s | %FileCheck %s

// A variadic definition takes the address of its caller's argument buffer
// as a trailing pointer in place of `...`. va_start stores it into the
// va_list, va_arg loads at the current pointer and advances it by the slot
// size (4 bytes for an i32 or a pointer, 8 for an i64 or a double, every
// slot 4-byte aligned), va_copy copies the pointer and va_end is erased. A
// double slot holds the i64 bits of the double.

// CHECK-LABEL: llvm.func @sum(
// CHECK-SAME: %[[N:[^:]+]]: i32, %[[VA:[^:]+]]: !llvm.ptr) -> i32
// CHECK: %[[AP:.+]] = llvm.alloca %{{.+}} x !llvm.ptr
// CHECK: %[[AQ:.+]] = llvm.alloca %{{.+}} x !llvm.ptr
// CHECK: llvm.store %[[VA]], %[[AP]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK: %[[P0:.+]] = llvm.load %[[AP]] {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK: %[[I:.+]] = llvm.load %[[P0]] {alignment = 4 : i64} : !llvm.ptr -> i32
// CHECK: %[[P1:.+]] = llvm.getelementptr %[[P0]][4] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK: llvm.store %[[P1]], %[[AP]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK: %[[P2:.+]] = llvm.load %[[AP]] {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK: %[[L:.+]] = llvm.load %[[P2]] {alignment = 4 : i64} : !llvm.ptr -> i64
// CHECK: %[[P3:.+]] = llvm.getelementptr %[[P2]][8] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK: llvm.store %[[P3]], %[[AP]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK: %[[P4:.+]] = llvm.load %[[AP]] {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK: %[[P:.+]] = llvm.load %[[P4]] {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK: %[[P5:.+]] = llvm.getelementptr %[[P4]][4] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK: llvm.store %[[P5]], %[[AP]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK: %[[COPY:.+]] = llvm.load %[[AP]] {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.store %[[COPY]], %[[AQ]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK: %[[Q0:.+]] = llvm.load %[[AQ]] {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK: %[[BITS:.+]] = llvm.load %[[Q0]] {alignment = 4 : i64} : !llvm.ptr -> i64
// CHECK: %[[D:.+]] = llvm.bitcast %[[BITS]] : i64 to f64
// CHECK: %[[Q1:.+]] = llvm.getelementptr %[[Q0]][8] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK: llvm.store %[[Q1]], %[[AQ]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK-NOT: llvm.intr.va
// CHECK-NOT: llvm.va_arg
// CHECK: llvm.return
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @sum(%n: i32, ...) -> i32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %ap = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %aq = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.intr.vastart %ap : !llvm.ptr
    %i = llvm.va_arg %ap : (!llvm.ptr) -> i32
    %l = llvm.va_arg %ap : (!llvm.ptr) -> i64
    %p = llvm.va_arg %ap : (!llvm.ptr) -> !llvm.ptr
    llvm.intr.vacopy %ap to %aq : !llvm.ptr, !llvm.ptr
    %d = llvm.va_arg %aq : (!llvm.ptr) -> f64
    llvm.intr.vaend %aq : !llvm.ptr
    llvm.intr.vaend %ap : !llvm.ptr
    %lt = llvm.trunc %l : i64 to i32
    %pv = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> i32
    %db = llvm.bitcast %d : f64 to i64
    %dt = llvm.trunc %db : i64 to i32
    %s0 = llvm.add %i, %lt : i32
    %s1 = llvm.add %s0, %pv : i32
    %s2 = llvm.add %s1, %dt : i32
    %s3 = llvm.add %s2, %n : i32
    llvm.return %s3 : i32
  }
}

// -----

// A variadic declaration takes the trailing pointer too. Each caller has
// one argument buffer, an entry-block alloca of 4-byte words as large as its
// largest variadic call, and stores the variadic arguments of every call
// into it at consecutive 4-byte-aligned offsets: an i32 (a char promoted by
// the caller) at 0, an i64 at 4, a pointer at 12 and a double, as its i64
// bits, at 16. The call passes the buffer instead of the variadic arguments
// and is no longer a tail call; a call without variadic arguments passes a
// null pointer.

// CHECK-LABEL: llvm.func @sum(i32, !llvm.ptr) -> i32
// CHECK-LABEL: llvm.func @caller(
// CHECK-SAME: %[[A:[^:]+]]: i32, %[[L:[^:]+]]: i64, %[[P:[^:]+]]: !llvm.ptr, %[[F:[^:]+]]: f32) -> i32
// CHECK: %[[ONE:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK: %[[BUFFER:.+]] = llvm.alloca %[[ONE]] x !llvm.array<6 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
// CHECK: %[[C:.+]] = llvm.ashr
// CHECK: %[[D:.+]] = llvm.fpext %[[F]] : f32 to f64
// CHECK: llvm.store %[[C]], %[[BUFFER]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK: %[[S4:.+]] = llvm.getelementptr %[[BUFFER]][4] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK: llvm.store %[[L]], %[[S4]] {alignment = 4 : i64} : i64, !llvm.ptr
// CHECK: %[[S12:.+]] = llvm.getelementptr %[[BUFFER]][12] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK: llvm.store %[[P]], %[[S12]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK: %[[S16:.+]] = llvm.getelementptr %[[BUFFER]][16] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK: %[[BITS:.+]] = llvm.bitcast %[[D]] : f64 to i64
// CHECK: llvm.store %[[BITS]], %[[S16]] {alignment = 4 : i64} : i64, !llvm.ptr
// CHECK: %[[R0:.+]] = llvm.call @sum(%[[A]], %[[BUFFER]]) : (i32 {llvm.noundef}, !llvm.ptr) -> i32
// CHECK: llvm.store %[[P]], %[[BUFFER]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK: %[[R1:.+]] = llvm.call @sum(%[[R0]], %[[BUFFER]]) : (i32, !llvm.ptr) -> i32
// CHECK: %[[NULL:.+]] = llvm.mlir.zero : !llvm.ptr
// CHECK: %[[R2:.+]] = llvm.call @sum(%[[R1]], %[[NULL]]) : (i32, !llvm.ptr) -> i32
// CHECK: llvm.return %[[R2]] : i32
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @sum(i32, ...) -> i32
  llvm.func @caller(%a: i32, %l: i64, %p: !llvm.ptr, %f: f32) -> i32 {
    %c24 = llvm.mlir.constant(24 : i32) : i32
    %shl = llvm.shl %a, %c24 : i32
    %c = llvm.ashr %shl, %c24 : i32
    %d = llvm.fpext %f : f32 to f64
    %r0 = llvm.call tail @sum(%a, %c, %l, %p, %d) vararg(!llvm.func<i32 (i32, ...)>) : (i32 {llvm.noundef}, i32 {llvm.noundef}, i64, !llvm.ptr, f64) -> i32
    %r1 = llvm.call @sum(%r0, %p) vararg(!llvm.func<i32 (i32, ...)>) : (i32, !llvm.ptr) -> i32
    %r2 = llvm.call @sum(%r1) vararg(!llvm.func<i32 (i32, ...)>) : (i32) -> i32
    llvm.return %r2 : i32
  }
}

// -----

// A structure is passed through a pointer to a byval copy: the caller copies
// it into an entry-block alloca of its type and stores that pointer into the
// slot, and va_arg reads the pointer.

// CHECK-LABEL: llvm.func @pass(
// CHECK-SAME: %[[S:[^:]+]]: !llvm.ptr {llvm.align = 4 : i64, llvm.byval = !llvm.struct<"struct.S", (i32, i32, i8)>}) -> i32
// CHECK-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-DAG: %[[BUFFER:.+]] = llvm.alloca %[[ONE]] x !llvm.array<2 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
// CHECK-DAG: %[[COPY:.+]] = llvm.alloca %[[ONE]] x !llvm.struct<"struct.S", (i32, i32, i8)> {alignment = 4 : i64} : (i32) -> !llvm.ptr
// CHECK: %[[SIZE:.+]] = llvm.mlir.constant(12 : i32) : i32
// CHECK: "llvm.intr.memcpy"(%[[COPY]], %[[S]], %[[SIZE]]) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
// CHECK: llvm.store %[[COPY]], %[[BUFFER]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK: %[[S4:.+]] = llvm.getelementptr %[[BUFFER]][4] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK: llvm.store %{{.+}}, %[[S4]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK: llvm.call @st(%{{.+}}, %[[BUFFER]]) : (i32, !llvm.ptr) -> i32
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @st(i32, ...) -> i32
  llvm.func @pass(%s: !llvm.ptr {llvm.align = 4 : i64, llvm.byval = !llvm.struct<"struct.S", (i32, i32, i8)>}) -> i32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %three = llvm.mlir.constant(3 : i32) : i32
    %r = llvm.call @st(%one, %s, %three) vararg(!llvm.func<i32 (i32, ...)>) : (i32, !llvm.ptr {llvm.align = 4 : i64, llvm.byval = !llvm.struct<"struct.S", (i32, i32, i8)>}, i32) -> i32
    llvm.return %r : i32
  }
}

// -----

// va_arg in a loop, in a function that is given the address of a va_list
// (vsum), is the same load and advance of the va_list.

// CHECK-LABEL: llvm.func @vsum(
// CHECK-SAME: %[[N:[^:]+]]: i32, %[[LIST:[^:]+]]: !llvm.ptr) -> i64
// CHECK: ^{{.+}}:  // pred:
// CHECK-NEXT: %[[CUR:.+]] = llvm.load %[[LIST]] {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT: %[[V:.+]] = llvm.load %[[CUR]] {alignment = 4 : i64} : !llvm.ptr -> i64
// CHECK-NEXT: %[[NEXT:.+]] = llvm.getelementptr %[[CUR]][8] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK-NEXT: llvm.store %[[NEXT]], %[[LIST]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK-LABEL: llvm.func @lsum(
// CHECK-SAME: %[[N:[^:]+]]: i32, %[[VA:[^:]+]]: !llvm.ptr) -> i64
// CHECK: llvm.store %[[VA]], %[[AP:[^ ]+]] {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
// CHECK: %[[R:.+]] = llvm.call @vsum(%[[N]], %[[AP]]) : (i32, !llvm.ptr) -> i64
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @vsum(%n: i32, %list: !llvm.ptr) -> i64 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %z = llvm.mlir.constant(0 : i64) : i64
    llvm.br ^loop(%c0, %z : i32, i64)
  ^loop(%i: i32, %acc: i64):
    %done = llvm.icmp "sge" %i, %n : i32
    llvm.cond_br %done, ^exit, ^body
  ^body:
    %v = llvm.va_arg %list : (!llvm.ptr) -> i64
    %next = llvm.add %acc, %v : i64
    %j = llvm.add %i, %c1 : i32
    llvm.br ^loop(%j, %next : i32, i64)
  ^exit:
    llvm.return %acc : i64
  }
  llvm.func @lsum(%n: i32, ...) -> i64 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %ap = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.intr.vastart %ap : !llvm.ptr
    %r = llvm.call @vsum(%n, %ap) : (i32, !llvm.ptr) -> i64
    llvm.intr.vaend %ap : !llvm.ptr
    llvm.return %r : i64
  }
}
