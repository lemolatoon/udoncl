// RUN: %vrc-opt --split-input-file --vrc-expand-constant-format-printf %s | %FileCheck %s

// printf with a constant format becomes calls of the UdonLibC output
// primitives on stdout (__udonlibc_stream(1)): each threads the count of
// bytes produced so far from 0 to the result. A literal run of two or more
// bytes is a new private constant, a single byte is a %c of a constant, and
// an int conversion without a width or precision passes 0 and -1. The
// flags of %d are UDONLIBC_PRINT_SIGNED (0x20) | 10 << 8. The format string
// has no other use and is erased.

// CHECK-NOT: "x=%d
// CHECK: llvm.mlir.global private unnamed_addr constant @__udonlibc_printf_text("x=")
// CHECK-LABEL: llvm.func @print_int(
// CHECK-SAME: %[[X:[^:]+]]: i32)
// CHECK: %[[ONE:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[OUT:.+]] = llvm.call @__udonlibc_stream(%[[ONE]]) : (i32) -> !llvm.ptr
// CHECK-NEXT: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[TEXT:.+]] = llvm.mlir.addressof @__udonlibc_printf_text : !llvm.ptr
// CHECK-NEXT: %[[TWO:.+]] = llvm.mlir.constant(2 : i32) : i32
// CHECK-NEXT: %[[C1:.+]] = llvm.call @__udonlibc_print_text(%[[OUT]], %[[ZERO]], %[[TEXT]], %[[TWO]]) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
// CHECK-NEXT: %[[W:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[P:.+]] = llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: %[[F:.+]] = llvm.mlir.constant(2592 : i32) : i32
// CHECK-NEXT: %[[C2:.+]] = llvm.call @__udonlibc_print_int32(%[[OUT]], %[[C1]], %[[X]], %[[W]], %[[P]], %[[F]]) : (!llvm.ptr, i32, i32, i32, i32, i32) -> i32
// CHECK-NEXT: %[[NL:.+]] = llvm.mlir.constant(10 : i32) : i32
// CHECK-NEXT: %[[W2:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[F2:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[C3:.+]] = llvm.call @__udonlibc_print_char(%[[OUT]], %[[C2]], %[[NL]], %[[W2]], %[[F2]]) : (!llvm.ptr, i32, i32, i32, i32) -> i32
// CHECK-NEXT: llvm.return %[[C3]] : i32
// CHECK-NOT: llvm.func @printf
// CHECK-DAG: llvm.func @__udonlibc_stream(i32) -> !llvm.ptr
// CHECK-DAG: llvm.func @__udonlibc_print_text(!llvm.ptr, i32, !llvm.ptr, i32) -> i32
// CHECK-DAG: llvm.func @__udonlibc_print_int32(!llvm.ptr, i32, i32, i32, i32, i32) -> i32
// CHECK-DAG: llvm.func @__udonlibc_print_char(!llvm.ptr, i32, i32, i32, i32) -> i32
llvm.mlir.global private unnamed_addr constant @".str"("x=%d\0A\00") {addr_space = 0 : i32, alignment = 1 : i64}
llvm.func @printf(!llvm.ptr, ...) -> i32
llvm.func @print_int(%x: i32) -> i32 {
  %format = llvm.mlir.addressof @".str" : !llvm.ptr
  %r = llvm.call @printf(%format, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  llvm.return %r : i32
}

// -----

// fprintf on stderr writes to the stream it was given. %s, %c and the `-`
// flag (UDONLIBC_PRINT_LEFT, 1); a `*` precision passes its argument, and
// %% is a literal byte.

// CHECK-LABEL: llvm.func @print_strings(
// CHECK-SAME: %[[S:[^:]+]]: !llvm.ptr, %[[N:[^:]+]]: i32, %[[C:[^:]+]]: i32)
// CHECK: %[[ERR:.+]] = llvm.call @__udonlibc_stream(%{{.+}}) : (i32) -> !llvm.ptr
// CHECK-NOT: llvm.call @fprintf
// CHECK: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[W:.+]] = llvm.mlir.constant(5 : i32) : i32
// CHECK-NEXT: %[[P:.+]] = llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: %[[F:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[C1:.+]] = llvm.call @__udonlibc_print_string(%[[ERR]], %[[ZERO]], %[[S]], %[[W]], %[[P]], %[[F]]) : (!llvm.ptr, i32, !llvm.ptr, i32, i32, i32) -> i32
// CHECK-NEXT: %[[BAR:.+]] = llvm.mlir.constant(124 : i32) : i32
// CHECK: %[[C2:.+]] = llvm.call @__udonlibc_print_char(%[[ERR]], %[[C1]], %[[BAR]], %{{.+}}, %{{.+}})
// CHECK-NEXT: %[[W3:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[F3:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[C3:.+]] = llvm.call @__udonlibc_print_string(%[[ERR]], %[[C2]], %[[S]], %[[W3]], %[[N]], %[[F3]])
// CHECK-NEXT: %[[W4:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[F4:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[C4:.+]] = llvm.call @__udonlibc_print_char(%[[ERR]], %[[C3]], %[[C]], %[[W4]], %[[F4]])
// CHECK-NEXT: %[[PERCENT:.+]] = llvm.mlir.constant(37 : i32) : i32
// CHECK: %[[C5:.+]] = llvm.call @__udonlibc_print_char(%[[ERR]], %[[C4]], %[[PERCENT]], %{{.+}}, %{{.+}})
// CHECK-NEXT: llvm.return %[[C5]] : i32
llvm.mlir.global private unnamed_addr constant @".str"("%-5s|%.*s%c%%\00") {addr_space = 0 : i32, alignment = 1 : i64}
llvm.func @__udonlibc_stream(i32) -> !llvm.ptr
llvm.func @fprintf(!llvm.ptr, !llvm.ptr, ...) -> i32
llvm.func @print_strings(%s: !llvm.ptr, %n: i32, %c: i32) -> i32 {
  %two = llvm.mlir.constant(2 : i32) : i32
  %err = llvm.call @__udonlibc_stream(%two) : (i32) -> !llvm.ptr
  %format = llvm.mlir.addressof @".str" : !llvm.ptr
  %r = llvm.call @fprintf(%err, %format, %s, %n, %s, %c) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32) -> i32
  llvm.return %r : i32
}

// -----

// snprintf writes to its buffer through the string primitives, which take
// the buffer and its size, and stores the terminator last. A 64-bit
// conversion is the int64 primitive; hh and h narrow the int argument
// (sign-extended for d, zero-extended for u), and %p is the unsigned
// alternate form in base 16 (UDONLIBC_PRINT_ALT 0x08 | 16 << 8) of the
// address.

// CHECK-LABEL: llvm.func @format_lengths(
// CHECK-SAME: %[[BUF:[^:]+]]: !llvm.ptr, %[[N:[^:]+]]: i32, %[[L:[^:]+]]: i64, %[[X:[^:]+]]: i32, %[[PTR:[^:]+]]: !llvm.ptr)
// CHECK: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: %[[F:.+]] = llvm.mlir.constant(2592 : i32) : i32
// CHECK-NEXT: %[[C1:.+]] = llvm.call @__udonlibc_string_print_int64(%[[BUF]], %[[N]], %[[ZERO]], %[[L]], %{{.+}}, %{{.+}}, %[[F]]) : (!llvm.ptr, i32, i32, i64, i32, i32, i32) -> i32
// CHECK: %[[C2:.+]] = llvm.call @__udonlibc_string_print_char(%[[BUF]], %[[N]], %[[C1]], %{{.+}}, %{{.+}}, %{{.+}}) : (!llvm.ptr, i32, i32, i32, i32, i32) -> i32
// CHECK-NEXT: %[[T8:.+]] = llvm.trunc %[[X]] : i32 to i8
// CHECK-NEXT: %[[S8:.+]] = llvm.sext %[[T8]] : i8 to i32
// CHECK: %[[F3:.+]] = llvm.mlir.constant(2592 : i32) : i32
// CHECK-NEXT: %[[C3:.+]] = llvm.call @__udonlibc_string_print_int32(%[[BUF]], %[[N]], %[[C2]], %[[S8]], %{{.+}}, %{{.+}}, %[[F3]]) : (!llvm.ptr, i32, i32, i32, i32, i32, i32) -> i32
// CHECK: %[[C4:.+]] = llvm.call @__udonlibc_string_print_char(%[[BUF]], %[[N]], %[[C3]]
// CHECK-NEXT: %[[T16:.+]] = llvm.trunc %[[X]] : i32 to i16
// CHECK-NEXT: %[[Z16:.+]] = llvm.zext %[[T16]] : i16 to i32
// CHECK: %[[F5:.+]] = llvm.mlir.constant(2560 : i32) : i32
// CHECK-NEXT: %[[C5:.+]] = llvm.call @__udonlibc_string_print_int32(%[[BUF]], %[[N]], %[[C4]], %[[Z16]], %{{.+}}, %{{.+}}, %[[F5]])
// CHECK: %[[C6:.+]] = llvm.call @__udonlibc_string_print_char(%[[BUF]], %[[N]], %[[C5]]
// CHECK-NEXT: %[[ADDR:.+]] = llvm.ptrtoint %[[PTR]] : !llvm.ptr to i32
// CHECK: %[[F7:.+]] = llvm.mlir.constant(4104 : i32) : i32
// CHECK-NEXT: %[[C7:.+]] = llvm.call @__udonlibc_string_print_int32(%[[BUF]], %[[N]], %[[C6]], %[[ADDR]], %{{.+}}, %{{.+}}, %[[F7]])
// CHECK-NEXT: %[[END:.+]] = llvm.call @__udonlibc_string_print_end(%[[BUF]], %[[N]], %[[C7]]) : (!llvm.ptr, i32, i32) -> i32
// CHECK-NEXT: llvm.return %[[END]] : i32
// CHECK-NOT: llvm.func @__udonlibc_stream
llvm.mlir.global private unnamed_addr constant @".str"("%lld:%hhd:%hu:%p\00") {addr_space = 0 : i32, alignment = 1 : i64}
llvm.func @snprintf(!llvm.ptr, i32, !llvm.ptr, ...) -> i32
llvm.func @format_lengths(%buf: !llvm.ptr, %n: i32, %l: i64, %x: i32, %p: !llvm.ptr) -> i32 {
  %format = llvm.mlir.addressof @".str" : !llvm.ptr
  %r = llvm.call @snprintf(%buf, %n, %format, %l, %x, %x, %p) vararg(!llvm.func<i32 (ptr, i32, ptr, ...)>) : (!llvm.ptr, i32, !llvm.ptr, i64, i32, i32, !llvm.ptr) -> i32
  llvm.return %r : i32
}

// -----

// sprintf has no bound: its size is SIZE_MAX (-1 as the 32-bit size_t). A
// `*` width passes its argument. # of o is UDONLIBC_PRINT_ALT | 8 << 8,
// and X is UDONLIBC_PRINT_UPPER (0x40) | 16 << 8, with a literal width and
// precision and the 0 flag (UDONLIBC_PRINT_ZERO, 0x10).

// CHECK-LABEL: llvm.func @format_unbounded(
// CHECK-SAME: %[[BUF:[^:]+]]: !llvm.ptr, %[[W:[^:]+]]: i32, %[[X:[^:]+]]: i32)
// CHECK: %[[SIZE:.+]] = llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[P:.+]] = llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: %[[F:.+]] = llvm.mlir.constant(2592 : i32) : i32
// CHECK-NEXT: %[[C1:.+]] = llvm.call @__udonlibc_string_print_int32(%[[BUF]], %[[SIZE]], %[[ZERO]], %[[X]], %[[W]], %[[P]], %[[F]])
// CHECK: %[[C2:.+]] = llvm.call @__udonlibc_string_print_char(%[[BUF]], %[[SIZE]], %[[C1]]
// CHECK-NEXT: %[[W3:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[P3:.+]] = llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: %[[F3:.+]] = llvm.mlir.constant(2056 : i32) : i32
// CHECK-NEXT: %[[C3:.+]] = llvm.call @__udonlibc_string_print_int32(%[[BUF]], %[[SIZE]], %[[C2]], %[[X]], %[[W3]], %[[P3]], %[[F3]])
// CHECK: %[[C4:.+]] = llvm.call @__udonlibc_string_print_char(%[[BUF]], %[[SIZE]], %[[C3]]
// CHECK-NEXT: %[[W5:.+]] = llvm.mlir.constant(12 : i32) : i32
// CHECK-NEXT: %[[P5:.+]] = llvm.mlir.constant(4 : i32) : i32
// CHECK-NEXT: %[[F5:.+]] = llvm.mlir.constant(4176 : i32) : i32
// CHECK-NEXT: %[[C5:.+]] = llvm.call @__udonlibc_string_print_int32(%[[BUF]], %[[SIZE]], %[[C4]], %[[X]], %[[W5]], %[[P5]], %[[F5]])
// CHECK-NEXT: llvm.call @__udonlibc_string_print_end(%[[BUF]], %[[SIZE]], %[[C5]])
llvm.mlir.global private unnamed_addr constant @".str"("%*d|%#o|%012.4X\00") {addr_space = 0 : i32, alignment = 1 : i64}
llvm.func @sprintf(!llvm.ptr, !llvm.ptr, ...) -> i32
llvm.func @format_unbounded(%buf: !llvm.ptr, %w: i32, %x: i32) -> i32 {
  %format = llvm.mlir.addressof @".str" : !llvm.ptr
  %r = llvm.call @sprintf(%buf, %format, %w, %x, %x, %x) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32) -> i32
  llvm.return %r : i32
}

// -----

// The integer variant of UdonLibC::printf_int names the same functions
// __i_<name>, which expand the same way. A format string with another use
// is kept, the same literal run in two calls is one constant, and a format
// at a constant offset into a string is read from there. An empty format
// produces nothing and returns 0, and the extra arguments are ignored.

// CHECK: llvm.mlir.global private unnamed_addr constant @__udonlibc_printf_text(" items")
// CHECK-NOT: @__udonlibc_printf_text_
// CHECK: llvm.mlir.global private unnamed_addr constant @".str"("%u items\00")
// CHECK-LABEL: llvm.func @integer_variant(
// CHECK: llvm.call @__udonlibc_string_print_int32(
// CHECK: llvm.mlir.addressof @__udonlibc_printf_text : !llvm.ptr
// CHECK: llvm.call @__udonlibc_string_print_text(
// CHECK: llvm.call @__udonlibc_string_print_end(
// CHECK: llvm.mlir.addressof @__udonlibc_printf_text : !llvm.ptr
// CHECK: llvm.call @__udonlibc_print_text(
// CHECK-NOT: llvm.call @__i_
// CHECK: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: llvm.call @__udonlibc_string_print_end(%{{.+}}, %{{.+}}, %[[ZERO]])
// CHECK: llvm.return
llvm.mlir.global private unnamed_addr constant @".str"("%u items\00") {addr_space = 0 : i32, alignment = 1 : i64}
llvm.func @__i_snprintf(!llvm.ptr, i32, !llvm.ptr, ...) -> i32
llvm.func @__i_printf(!llvm.ptr, ...) -> i32
llvm.func @integer_variant(%buf: !llvm.ptr, %n: i32, %x: i32, %slot: !llvm.ptr) -> i32 {
  %format = llvm.mlir.addressof @".str" : !llvm.ptr
  llvm.store %format, %slot : !llvm.ptr, !llvm.ptr
  %r = llvm.call @__i_snprintf(%buf, %n, %format, %x) vararg(!llvm.func<i32 (ptr, i32, ptr, ...)>) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
  %items = llvm.getelementptr inbounds %format[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<9 x i8>
  %s = llvm.call @__i_printf(%items) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr) -> i32
  %empty = llvm.getelementptr inbounds %format[8] : (!llvm.ptr) -> !llvm.ptr, i8
  %t = llvm.call @__i_snprintf(%buf, %n, %empty, %x, %x) vararg(!llvm.func<i32 (ptr, i32, ptr, ...)>) : (!llvm.ptr, i32, !llvm.ptr, i32, i32) -> i32
  %sum = llvm.add %r, %s : i32
  %all = llvm.add %sum, %t : i32
  llvm.return %all : i32
}

// -----

// Calls outside the scope keep the generic path: float conversions,
// positional arguments, %n, wide characters and strings, length modifiers
// Picolibc reads differently (L), %% with flags, unknown or cut-off
// conversions, a width or precision mixed from `*` and digits, two
// precisions, an argument of the wrong type or a missing argument, a
// format that is not a constant string, stdin and a stream that is not a
// constant stdout or stderr.

// CHECK-LABEL: llvm.func @fallbacks(
// CHECK-COUNT-21: llvm.call @{{printf|fprintf|snprintf}}(
// CHECK-NOT: __udonlibc_print
// CHECK: llvm.return
llvm.mlir.global private unnamed_addr constant @f0("%f\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f1("%1$d\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f2("%n\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f3("%ls\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f4("%lc\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f5("%Ld\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f6("%5%\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f7("%y\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f8("abc%\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f9("%5*d\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f10("%*5d\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f11("%.1.2d\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f12("%d\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f13("%lld\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f14("%s\00") {addr_space = 0 : i32}
llvm.mlir.global private @mutable("%d\00") {addr_space = 0 : i32}
llvm.mlir.global private unnamed_addr constant @f16("%l5d\00") {addr_space = 0 : i32}
llvm.func @__udonlibc_stream(i32) -> !llvm.ptr
llvm.func @printf(!llvm.ptr, ...) -> i32
llvm.func @fprintf(!llvm.ptr, !llvm.ptr, ...) -> i32
llvm.func @snprintf(!llvm.ptr, i32, !llvm.ptr, ...) -> i32
llvm.func @fallbacks(%x: i32, %l: i64, %d: f64, %p: !llvm.ptr, %format: !llvm.ptr, %stream: !llvm.ptr) {
  %0 = llvm.mlir.addressof @f0 : !llvm.ptr
  %r0 = llvm.call @printf(%0, %d) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, f64) -> i32
  %1 = llvm.mlir.addressof @f1 : !llvm.ptr
  %r1 = llvm.call @printf(%1, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  %2 = llvm.mlir.addressof @f2 : !llvm.ptr
  %r2 = llvm.call @printf(%2, %p) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
  %3 = llvm.mlir.addressof @f3 : !llvm.ptr
  %r3 = llvm.call @printf(%3, %p) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
  %4 = llvm.mlir.addressof @f4 : !llvm.ptr
  %r4 = llvm.call @printf(%4, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  %5 = llvm.mlir.addressof @f5 : !llvm.ptr
  %r5 = llvm.call @printf(%5, %l) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i64) -> i32
  %6 = llvm.mlir.addressof @f6 : !llvm.ptr
  %r6 = llvm.call @printf(%6) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr) -> i32
  %7 = llvm.mlir.addressof @f7 : !llvm.ptr
  %r7 = llvm.call @printf(%7, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  %8 = llvm.mlir.addressof @f8 : !llvm.ptr
  %r8 = llvm.call @printf(%8) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr) -> i32
  %9 = llvm.mlir.addressof @f9 : !llvm.ptr
  %r9 = llvm.call @printf(%9, %x, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32, i32) -> i32
  %10 = llvm.mlir.addressof @f10 : !llvm.ptr
  %r10 = llvm.call @printf(%10, %x, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32, i32) -> i32
  %11 = llvm.mlir.addressof @f11 : !llvm.ptr
  %r11 = llvm.call @printf(%11, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  // %d of a long long, %lld of an int, %s of an int and %d without its
  // argument.
  %12 = llvm.mlir.addressof @f12 : !llvm.ptr
  %r12 = llvm.call @printf(%12, %l) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i64) -> i32
  %13 = llvm.mlir.addressof @f13 : !llvm.ptr
  %r13 = llvm.call @printf(%13, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  %14 = llvm.mlir.addressof @f14 : !llvm.ptr
  %r14 = llvm.call @printf(%14, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  %r15 = llvm.call @printf(%12) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr) -> i32
  // A format that is an argument or a mutable global.
  %r16 = llvm.call @printf(%format, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  %m = llvm.mlir.addressof @mutable : !llvm.ptr
  %r17 = llvm.call @printf(%m, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  // stdin and a stream that is not known.
  %zero = llvm.mlir.constant(0 : i32) : i32
  %in = llvm.call @__udonlibc_stream(%zero) : (i32) -> !llvm.ptr
  %r18 = llvm.call @fprintf(%in, %12, %x) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, i32) -> i32
  %r19 = llvm.call @fprintf(%stream, %12, %x) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, i32) -> i32
  // A length modifier before a width, and a flag Picolibc does not take
  // there.
  %16 = llvm.mlir.addressof @f16 : !llvm.ptr
  %r20 = llvm.call @snprintf(%p, %x, %16, %l) vararg(!llvm.func<i32 (ptr, i32, ptr, ...)>) : (!llvm.ptr, i32, !llvm.ptr, i64) -> i32
  llvm.return
}

// -----

// A printf family function that the module defines is not UdonLibC's, and
// a primitive name taken by a symbol of another type keeps the call.

// CHECK-LABEL: llvm.func @defined(
// CHECK: llvm.call @printf(
// CHECK-LABEL: llvm.func @taken(
// CHECK: llvm.call @snprintf(
// CHECK-NOT: llvm.call @__udonlibc
llvm.mlir.global private unnamed_addr constant @".str"("%d\00") {addr_space = 0 : i32}
llvm.func @printf(%format: !llvm.ptr, ...) -> i32 {
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.return %0 : i32
}
llvm.func @defined(%x: i32) -> i32 {
  %format = llvm.mlir.addressof @".str" : !llvm.ptr
  %r = llvm.call @printf(%format, %x) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
  llvm.return %r : i32
}
llvm.func @snprintf(!llvm.ptr, i32, !llvm.ptr, ...) -> i32
llvm.func @__udonlibc_string_print_int32(i32) -> i32
llvm.func @taken(%buf: !llvm.ptr, %n: i32, %x: i32) -> i32 {
  %format = llvm.mlir.addressof @".str" : !llvm.ptr
  %r = llvm.call @snprintf(%buf, %n, %format, %x) vararg(!llvm.func<i32 (ptr, i32, ptr, ...)>) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
  llvm.return %r : i32
}

// -----

// Clang emits the empty format as an all-zero array, which is imported as
// dense i8 elements: it produces nothing, and the format is erased.

// CHECK-NOT: @".str"
// CHECK-LABEL: llvm.func @empty(
// CHECK-SAME: %[[BUF:[^:]+]]: !llvm.ptr, %[[N:[^:]+]]: i32)
// CHECK-NEXT: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: %[[END:.+]] = llvm.call @__udonlibc_string_print_end(%[[BUF]], %[[N]], %[[ZERO]])
// CHECK-NEXT: llvm.return %[[END]] : i32
llvm.mlir.global private unnamed_addr constant @".str"(dense<0> : tensor<1xi8>) {addr_space = 0 : i32, alignment = 1 : i64} : !llvm.array<1 x i8>
llvm.func @snprintf(!llvm.ptr, i32, !llvm.ptr, ...) -> i32
llvm.func @empty(%buf: !llvm.ptr, %n: i32) -> i32 {
  %format = llvm.mlir.addressof @".str" : !llvm.ptr
  %r = llvm.call @snprintf(%buf, %n, %format) vararg(!llvm.func<i32 (ptr, i32, ptr, ...)>) : (!llvm.ptr, i32, !llvm.ptr) -> i32
  llvm.return %r : i32
}
