// RUN: not %vrc-opt --split-input-file --vrc-link-host-libraries="libraries=%/S/Inputs/link-host-libraries-libc.mlir,%/S/Inputs/link-host-libraries-libm.mlir,%/S/Inputs/link-host-libraries-alias.mlir" %s 2>&1 | %FileCheck %s
// RUN: not %vrc-opt --split-input-file --vrc-link-host-libraries="libraries=%/S/Inputs/link-host-libraries-missing.mlir" %s 2>&1 | %FileCheck %s --check-prefix=MISSING
// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-link-host-libraries %s

// MISSING: error: cannot load host library '{{.*}}link-host-libraries-missing.mlir'

// Two libraries that publicly define a needed symbol are an error that names
// the symbol and both libraries.

// CHECK: link-host-libraries-invalid.mlir:[[@LINE+5]]:{{[0-9]+}}: error: 'abs' is defined by host library '{{.*}}link-host-libraries-libc.mlir' and by host library '{{.*}}link-host-libraries-libm.mlir'
// CHECK: link-host-libraries-libc.mlir:{{[0-9]+}}:{{[0-9]+}}: note: first definition
// CHECK: link-host-libraries-libm.mlir:{{[0-9]+}}:{{[0-9]+}}: note: second definition
llvm.func @abs(i32) -> i32
llvm.func @main(%x: i32) -> i32 {
  %r = llvm.call @abs(%x) : (i32) -> i32
  llvm.return %r : i32
}

// -----

// A program declaration replaced by a pulled definition must have its type.

// CHECK: link-host-libraries-invalid.mlir:[[@LINE+2]]:{{[0-9]+}}: error: 'atoi' is declared with type '!llvm.func<i64 (ptr)>' but host library '{{.*}}link-host-libraries-libc.mlir' defines it with type '!llvm.func<i32 (ptr)>'
// CHECK: link-host-libraries-libc.mlir:{{[0-9]+}}:{{[0-9]+}}: note: library definition
llvm.func @atoi(!llvm.ptr) -> i64
llvm.func @main(%s: !llvm.ptr) -> i64 {
  %r = llvm.call @atoi(%s) : (!llvm.ptr) -> i64
  llvm.return %r : i64
}

// -----

// Aliases and comdats are rejected only when a needed symbol uses them.

// CHECK: link-host-libraries-invalid.mlir:[[@LINE+3]]:{{[0-9]+}}: error: host library '{{.*}}link-host-libraries-alias.mlir' defines 'aliased' with an LLVM alias, which LinkHostLibraries does not support
llvm.mlir.global external @aliased() {addr_space = 0 : i32} : i32
llvm.func @main() -> !llvm.ptr {
  %p = llvm.mlir.addressof @aliased : !llvm.ptr
  llvm.return %p : !llvm.ptr
}

// -----

// CHECK: link-host-libraries-invalid.mlir:[[@LINE+3]]:{{[0-9]+}}: error: host library '{{.*}}link-host-libraries-alias.mlir' defines 'folded' in a comdat, which LinkHostLibraries does not support
llvm.func @folded()
llvm.func @main() {
  llvm.call @folded() : () -> ()
  llvm.return
}

// -----

// Pulled library code binds to a program definition only if the types agree.

// CHECK: link-host-libraries-libc.mlir:{{[0-9]+}}:{{[0-9]+}}: error: host library '{{.*}}link-host-libraries-libc.mlir' expects 'udonlibc_write' to be a 'llvm.func' of type '!llvm.func<i32 (i32)>' but it resolves to a 'llvm.func' of type '!llvm.func<i64 (i64)>'
// CHECK: link-host-libraries-invalid.mlir:[[@LINE+1]]:{{[0-9]+}}: note: resolved symbol
llvm.func @udonlibc_write(%c: i64) -> i64 {
  llvm.return %c : i64
}
llvm.func @putchar(i32) -> i32
llvm.func @main(%c: i32) -> i32 {
  %r = llvm.call @putchar(%c) : (i32) -> i32
  llvm.return %r : i32
}

// -----

// A program static never satisfies a reference from library code.

// CHECK: link-host-libraries-libc.mlir:{{[0-9]+}}:{{[0-9]+}}: error: host library '{{.*}}link-host-libraries-libc.mlir' references 'udonlibc_write', which the program defines with internal linkage
llvm.func internal @udonlibc_write(%c: i32) -> i32 {
  llvm.return %c : i32
}
llvm.func @putchar(i32) -> i32
llvm.func @main(%c: i32) -> i32 {
  %r = llvm.call @putchar(%c) : (i32) -> i32
  llvm.return %r : i32
}

// -----

// Object linking errors, checked by the --verify-diagnostics run without
// libraries; the archive cases above link nothing in that run.

// A library definition of a function the Host declares with another type.
module {
  // expected-error @+1 {{Host library definition has a mismatched ABI for clFinish: expected '(i32) -> i32', recovered '(i32, i32) -> i32'}}
  func.func private @clFinish(i32) -> i32
  module attributes {udoncl.host_library} {
    func.func @clFinish(%queue: i32, %flags: i32) -> i32 {
      return %queue : i32
    }
  }
}

// -----

// An external definition in both the Host and the library.
module {
  func.func @udoncl_entry() -> i32 {
    %one = arith.constant 1 : i32
    return %one : i32
  }
  module attributes {udoncl.host_library} {
    // expected-error @+1 {{Host library redefines udoncl_entry, which the Host defines}}
    func.func @udoncl_entry() -> i32 {
      %two = arith.constant 2 : i32
      return %two : i32
    }
  }
}
