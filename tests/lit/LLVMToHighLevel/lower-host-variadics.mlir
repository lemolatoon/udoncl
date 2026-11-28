// RUN: %vrc-opt --split-input-file --vrc-lower-host-variadics %s | %FileCheck %s

// A variadic definition takes the va stack index of its first variadic
// argument as a trailing i32 in place of `...`. va_start stores it into the
// va_list, va_arg reads the va stack at the index the va_list holds and
// advances it by the slot words (1 for an i32 or a pointer, 2 for an i64 or
// a double, low word first), va_copy copies the index and va_end is erased.
// A double slot holds the i64 bits of the double, which a bitcast of the
// double to i64 reads directly. No va_arg touches the raw heap: the only
// loads and stores are of the va_list itself.

// CHECK: module attributes {{{.*}}vrc.va_stack_words = 1 : i32
// CHECK-LABEL: llvm.func @sum(
// CHECK-SAME: %[[N:[^:]+]]: i32, %[[VA:[^:]+]]: i32) -> i32
// CHECK: %[[AP:.+]] = llvm.alloca %{{.+}} x !llvm.ptr
// CHECK: %[[AQ:.+]] = llvm.alloca %{{.+}} x !llvm.ptr
// CHECK: llvm.store %[[VA]], %[[AP]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK: %[[I0:.+]] = llvm.load %[[AP]] {alignment = 4 : i64} : !llvm.ptr -> i32
// CHECK-NEXT: %[[I:.+]] = udonhl.va_stack_get[%[[I0]]] : i32
// CHECK-NEXT: %[[ONE:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[I1:.+]] = llvm.add %[[I0]], %[[ONE]] : i32
// CHECK-NEXT: llvm.store %[[I1]], %[[AP]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK-NEXT: %[[J0:.+]] = llvm.load %[[AP]] {alignment = 4 : i64} : !llvm.ptr -> i32
// CHECK-NEXT: %[[LOW:.+]] = udonhl.va_stack_get[%[[J0]]] : i32
// CHECK-NEXT: %[[ONE1:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[HI:.+]] = llvm.add %[[J0]], %[[ONE1]] : i32
// CHECK-NEXT: %[[HIGH:.+]] = udonhl.va_stack_get[%[[HI]]] : i32
// CHECK-NEXT: %[[C31:.+]] = llvm.mlir.constant(31 : i32) : i32
// CHECK-NEXT: %[[SIGN:.+]] = llvm.ashr %[[LOW]], %[[C31]] : i32
// CHECK-NEXT: %[[ADJ:.+]] = llvm.xor %[[HIGH]], %[[SIGN]] : i32
// CHECK-NEXT: %[[ADJ64:.+]] = llvm.sext %[[ADJ]] : i32 to i64
// CHECK-NEXT: %[[C32:.+]] = llvm.mlir.constant(32 : i64) : i64
// CHECK-NEXT: %[[SHIFTED:.+]] = llvm.shl %[[ADJ64]], %[[C32]] : i64
// CHECK-NEXT: %[[LOW64:.+]] = llvm.sext %[[LOW]] : i32 to i64
// CHECK-NEXT: %[[L:.+]] = llvm.xor %[[SHIFTED]], %[[LOW64]] : i64
// CHECK-NEXT: %[[TWO:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: %[[J2:.+]] = llvm.add %[[J0]], %[[TWO]] : i32
// CHECK-NEXT: llvm.store %[[J2]], %[[AP]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK-NEXT: %[[K0:.+]] = llvm.load %[[AP]] {alignment = 4 : i64} : !llvm.ptr -> i32
// CHECK-NEXT: %[[WORD:.+]] = udonhl.va_stack_get[%[[K0]]] : i32
// CHECK-NEXT: %[[P:.+]] = llvm.inttoptr %[[WORD]] : i32 to !llvm.ptr
// CHECK: llvm.store %{{.+}}, %[[AP]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK-NEXT: %[[COPY:.+]] = llvm.load %[[AP]] {alignment = 4 : i64} : !llvm.ptr -> i32
// CHECK-NEXT: llvm.store %[[COPY]], %[[AQ]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK-NEXT: %[[Q0:.+]] = llvm.load %[[AQ]] {alignment = 4 : i64} : !llvm.ptr -> i32
// CHECK-NEXT: udonhl.va_stack_get[%[[Q0]]] : i32
// CHECK: %[[BITS:.+]] = llvm.xor %{{.+}}, %{{.+}} : i64
// CHECK-NEXT: %[[TWO1:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: %[[Q2:.+]] = llvm.add %[[Q0]], %[[TWO1]] : i32
// CHECK-NEXT: llvm.store %[[Q2]], %[[AQ]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK-NOT: llvm.intr.va
// CHECK-NOT: llvm.va_arg
// CHECK-NOT: llvm.bitcast
// CHECK: llvm.load %[[P]] {alignment = 4 : i64} : !llvm.ptr -> i32
// CHECK-NEXT: llvm.trunc %[[BITS]] : i64 to i32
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

// A variadic declaration takes the trailing index too. The variadic
// arguments of every call of a caller go to the caller's region of the va
// stack at constant indices: an i32 (a char promoted by the caller) at word
// 0, an i64 at 1 and 2 (low word first), a pointer at 3 as its byte address
// and a float promoted to double, as the two words of the i64 bits of the
// double (one udonhl.float_to_double_bits), at 4 and 5. The call
// passes the region's index instead of the variadic arguments and is no
// longer a tail call; a call without variadic arguments passes 0. The second
// caller's region follows the first: the va stack is 6 + 2 words.

// CHECK: module attributes {{{.*}}vrc.va_stack_words = 8 : i32
// CHECK-LABEL: llvm.func @sum(i32, i32) -> i32
// CHECK-LABEL: llvm.func @caller(
// CHECK-SAME: %[[A:[^:]+]]: i32, %[[L:[^:]+]]: i64, %[[P:[^:]+]]: !llvm.ptr, %[[F:[^:]+]]: f32) -> i32
// CHECK-NOT: llvm.alloca
// CHECK: %[[C:.+]] = llvm.ashr
// CHECK-NEXT: %[[W0:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %[[C]], [%[[W0]]] : i32
// CHECK-NEXT: %[[C32:.+]] = llvm.mlir.constant(32 : i64) : i64
// CHECK-NEXT: %[[LH:.+]] = llvm.lshr %[[L]], %[[C32]] : i64
// CHECK-NEXT: %[[LLOW:.+]] = llvm.trunc %[[L]] : i64 to i32
// CHECK-NEXT: %[[LHIGH:.+]] = llvm.trunc %[[LH]] : i64 to i32
// CHECK-NEXT: %[[W1:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %[[LLOW]], [%[[W1]]] : i32
// CHECK-NEXT: %[[W2:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %[[LHIGH]], [%[[W2]]] : i32
// CHECK-NEXT: %[[PADDRESS:.+]] = llvm.ptrtoint %[[P]] : !llvm.ptr to i32
// CHECK-NEXT: %[[W3:.+]] = llvm.mlir.constant(3 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %[[PADDRESS]], [%[[W3]]] : i32
// CHECK-NEXT: %[[BITS:.+]] = udonhl.float_to_double_bits %[[F]]
// CHECK: %[[DLOW:.+]] = llvm.trunc %[[BITS]] : i64 to i32
// CHECK: %[[W4:.+]] = llvm.mlir.constant(4 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %[[DLOW]], [%[[W4]]] : i32
// CHECK: %[[W5:.+]] = llvm.mlir.constant(5 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %{{.+}}, [%[[W5]]] : i32
// CHECK-NEXT: %[[BASE:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[R0:.+]] = llvm.call @sum(%[[A]], %[[BASE]]) : (i32 {llvm.noundef}, i32) -> i32
// CHECK-NEXT: %[[PADDRESS1:.+]] = llvm.ptrtoint %[[P]] : !llvm.ptr to i32
// CHECK-NEXT: %[[W01:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %[[PADDRESS1]], [%[[W01]]] : i32
// CHECK-NEXT: %[[BASE1:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[R1:.+]] = llvm.call @sum(%[[R0]], %[[BASE1]]) : (i32, i32) -> i32
// CHECK-NEXT: %[[NONE:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[R2:.+]] = llvm.call @sum(%[[R1]], %[[NONE]]) : (i32, i32) -> i32
// CHECK-NEXT: llvm.return %[[R2]] : i32
// CHECK-LABEL: llvm.func @second(
// CHECK: %[[W6:.+]] = llvm.mlir.constant(6 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %{{.+}}, [%[[W6]]] : i32
// CHECK: %[[W7:.+]] = llvm.mlir.constant(7 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %{{.+}}, [%[[W7]]] : i32
// CHECK-NEXT: %[[BASE2:.+]] = llvm.mlir.constant(6 : i32) : i32
// CHECK-NEXT: llvm.call @sum(%{{.+}}, %[[BASE2]]) : (i32, i32) -> i32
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
  llvm.func @second(%a: i32, %b: i32) -> i32 {
    %r = llvm.call @sum(%a, %a, %b) vararg(!llvm.func<i32 (i32, ...)>) : (i32, i32, i32) -> i32
    llvm.return %r : i32
  }
}

// -----

// A structure is passed through a pointer to a byval copy: the caller copies
// it into an entry-block alloca of its type in the raw heap and stores the
// copy's byte address into the one-word slot, and va_arg reads the pointer.

// CHECK-LABEL: llvm.func @pass(
// CHECK-SAME: %[[S:[^:]+]]: !llvm.ptr {llvm.align = 4 : i64, llvm.byval = !llvm.struct<"struct.S", (i32, i32, i8)>}) -> i32
// CHECK: %[[ONE:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[COPY:.+]] = llvm.alloca %[[ONE]] x !llvm.struct<"struct.S", (i32, i32, i8)> {alignment = 4 : i64} : (i32) -> !llvm.ptr
// CHECK: %[[SIZE:.+]] = llvm.mlir.constant(12 : i32) : i32
// CHECK-NEXT: "llvm.intr.memcpy"(%[[COPY]], %[[S]], %[[SIZE]]) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
// CHECK-NEXT: %[[ADDRESS:.+]] = llvm.ptrtoint %[[COPY]] : !llvm.ptr to i32
// CHECK-NEXT: %[[W0:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %[[ADDRESS]], [%[[W0]]] : i32
// CHECK-NEXT: %[[W1:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: udonhl.va_stack_set %{{.+}}, [%[[W1]]] : i32
// CHECK: llvm.call @st(%{{.+}}, %{{.+}}) : (i32, i32) -> i32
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
// (vsum), is the same read and advance of the index the va_list holds.

// CHECK-LABEL: llvm.func @vsum(
// CHECK-SAME: %[[N:[^:]+]]: i32, %[[LIST:[^:]+]]: !llvm.ptr) -> i64
// CHECK: ^{{.+}}:  // pred:
// CHECK-NEXT: %[[CUR:.+]] = llvm.load %[[LIST]] {alignment = 4 : i64} : !llvm.ptr -> i32
// CHECK-NEXT: udonhl.va_stack_get[%[[CUR]]] : i32
// CHECK: %[[TWO:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: %[[NEXT:.+]] = llvm.add %[[CUR]], %[[TWO]] : i32
// CHECK-NEXT: llvm.store %[[NEXT]], %[[LIST]] {alignment = 4 : i64} : i32, !llvm.ptr
// CHECK-LABEL: llvm.func @lsum(
// CHECK-SAME: %[[N:[^:]+]]: i32, %[[VA:[^:]+]]: i32) -> i64
// CHECK: llvm.store %[[VA]], %[[AP:[^ ]+]] {alignment = 4 : i64} : i32, !llvm.ptr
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

// -----

// A program without varargs has no va stack.

// CHECK-NOT: vrc.va_stack_words
// CHECK-LABEL: llvm.func @plain(
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @plain(%a: i32) -> i32 {
    llvm.return %a : i32
  }
}

// -----

// A double slot holds the i64 bits of the double, and the Host has no
// double values. A float promoted to double for a slot is one
// udonhl.float_to_double_bits, a double constant is its bits and a va_arg
// double passed on is the bits it was read as. A va_arg double truncated to
// float is one udonhl.double_bits_to_float of the two words, and a va_arg
// double bitcast to i64 is just the two words.

// CHECK-LABEL: llvm.func @callee(
// CHECK: %[[FIRST:.+]] = llvm.xor %{{.+}}, %{{.+}} : i64
// CHECK-NOT: llvm.bitcast
// CHECK-NOT: llvm.fptrunc
// CHECK: %[[F:.+]] = udonhl.double_bits_to_float %[[FIRST]]
// CHECK: %[[SECOND:.+]] = llvm.xor %{{.+}}, %{{.+}} : i64
// CHECK: %[[THIRD:.+]] = llvm.xor %{{.+}}, %{{.+}} : i64
// CHECK: %[[THIRDHIGH:.+]] = llvm.lshr %[[THIRD]], %{{.+}} : i64
// CHECK-NEXT: %[[THIRDLOW:.+]] = llvm.trunc %[[THIRD]] : i64 to i32
// CHECK: udonhl.va_stack_set %[[THIRDLOW]], [%{{.+}}] : i32
// CHECK: llvm.call @average(%{{.+}}, %{{.+}}) : (i32, i32) -> f32
// CHECK: llvm.add %[[SECOND]], %{{.+}} : i64
// CHECK-NOT: f64
// CHECK-LABEL: llvm.func @caller(
// CHECK-SAME: %[[X:[^:]+]]: f32) -> f32
// CHECK: %[[WIDE:.+]] = udonhl.float_to_double_bits %[[X]]
// CHECK: llvm.trunc %[[WIDE]] : i64 to i32
// CHECK: %[[HALF:.+]] = llvm.mlir.constant(4609434218613702656 : i64) : i64
// CHECK: llvm.trunc %[[HALF]] : i64 to i32
// CHECK: llvm.call @average(
// CHECK-NOT: f64
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @average(i32, ...) -> f32
  llvm.func @callee(%n: i32, ...) -> i64 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %ap = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.intr.vastart %ap : !llvm.ptr
    %d = llvm.va_arg %ap : (!llvm.ptr) -> f64
    %f = llvm.fptrunc %d : f64 to f32
    %e = llvm.va_arg %ap : (!llvm.ptr) -> f64
    %b = llvm.bitcast %e : f64 to i64
    %g = llvm.va_arg %ap : (!llvm.ptr) -> f64
    %r = llvm.call @average(%n, %g) vararg(!llvm.func<f32 (i32, ...)>) : (i32, f64) -> f32
    llvm.intr.vaend %ap : !llvm.ptr
    %fr = llvm.fadd %f, %r : f32
    %fb = llvm.bitcast %fr : f32 to i32
    %fw = llvm.zext %fb : i32 to i64
    %s = llvm.add %b, %fw : i64
    llvm.return %s : i64
  }
  llvm.func @caller(%x: f32) -> f32 {
    %two = llvm.mlir.constant(2 : i32) : i32
    %d = llvm.fpext %x : f32 to f64
    %half = llvm.mlir.constant(1.5 : f64) : f64
    %r = llvm.call @average(%two, %d, %half) vararg(!llvm.func<f32 (i32, ...)>) : (i32, f64, f64) -> f32
    llvm.return %r : f32
  }
}
