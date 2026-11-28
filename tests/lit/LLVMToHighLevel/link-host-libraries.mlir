// RUN: %vrc-opt --split-input-file --vrc-link-host-libraries="libraries=%/S/Inputs/link-host-libraries-libc.mlir,%/S/Inputs/link-host-libraries-libm.mlir" %s | %FileCheck %s --implicit-check-not=unused_function --implicit-check-not=udoncl.library_marker --implicit-check-not="llvm.func @strlen(" --implicit-check-not="internal @udonlibc_write" --implicit-check-not="internal @abs"
// RUN: %vrc-opt --split-input-file --vrc-link-host-libraries %s | %FileCheck %s --check-prefix=OBJECT

// Archive linking: every program symbol is kept, and only the undefined
// references of the program are resolved from public library definitions,
// transitively. A program declaration is replaced by the pulled definition,
// and every pulled symbol becomes internal. Library module attributes and
// unused library definitions never reach the program. Both libraries define
// @abs, which is not an error because nothing needs it.

// CHECK-LABEL: module {
// CHECK: llvm.func @main(
// CHECK: llvm.call @strlen(
// CHECK: llvm.func internal @strlen(
// CHECK: llvm.call @strnlen(
// CHECK: llvm.func internal @sqrtf(
// CHECK: llvm.func internal @strnlen(
module {
  llvm.func @strlen(!llvm.ptr) -> i32
  llvm.func @sqrtf(f32) -> f32
  llvm.func @main(%s: !llvm.ptr, %x: f32) -> f32 {
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i32
    %r = llvm.call @sqrtf(%x) : (f32) -> f32
    llvm.return %r : f32
  }
}

// -----

// Globals are pulled through llvm.mlir.addressof, also from the initializer
// region of a pulled global.

// CHECK-LABEL: module {
// CHECK: llvm.func @main(
// CHECK: llvm.func internal @__errno()
// CHECK-NEXT: llvm.mlir.addressof @errno
// CHECK: llvm.mlir.global internal constant @stdout_handle()
// CHECK-NEXT: llvm.mlir.addressof @stdout_buffer
// CHECK: llvm.mlir.global internal @errno(0 : i32)
// CHECK: llvm.mlir.global internal @stdout_buffer(0 : i32)
// CHECK-NOT: llvm.mlir.global external
module {
  llvm.func @__errno() -> !llvm.ptr
  llvm.mlir.global external @stdout_handle() {addr_space = 0 : i32} : !llvm.ptr
  llvm.func @main() -> !llvm.ptr {
    %e = llvm.call @__errno() : () -> !llvm.ptr
    %h = llvm.mlir.addressof @stdout_handle : !llvm.ptr
    llvm.return %h : !llvm.ptr
  }
}

// -----

// A program definition wins over a library definition, also for references
// from pulled library code. Weak and linkonce_odr library definitions are
// pulled like any other public definition and become internal.

// CHECK-LABEL: module {
// CHECK: llvm.func @udonlibc_write(%[[C:.+]]: i32) -> i32 {
// CHECK-NEXT: llvm.return %[[C]] : i32
// CHECK: llvm.func @main(
// CHECK: llvm.func internal @putchar(
// CHECK-NEXT: llvm.call @udonlibc_write(
// CHECK: llvm.func internal @udonlibc_atexit()
// CHECK: llvm.func internal @labs(
// CHECK-NOT: -7 : i32
module {
  llvm.func @udonlibc_write(%c: i32) -> i32 {
    llvm.return %c : i32
  }
  llvm.func @putchar(i32) -> i32
  llvm.func @udonlibc_atexit()
  llvm.func @labs(i32) -> i32
  llvm.func @main(%c: i32) -> i32 {
    %r = llvm.call @putchar(%c) : (i32) -> i32
    llvm.call @udonlibc_atexit() : () -> ()
    %a = llvm.call @labs(%r) : (i32) -> i32
    llvm.return %a : i32
  }
}

// -----

// Library statics never bind to program symbols: a static whose name the
// program (or the library itself) already uses is renamed, and only the
// pulled library code is rewritten to the new name.

// CHECK-LABEL: module {
// CHECK: llvm.mlir.global internal @seed(42 : i32)
// CHECK: llvm.func @next(
// CHECK: llvm.func @main(
// CHECK-NEXT: llvm.call @rand()
// CHECK-NEXT: llvm.call @next(
// CHECK-NEXT: llvm.mlir.addressof @seed :
// CHECK: llvm.func internal @rand()
// CHECK-NEXT: llvm.mlir.addressof @seed_1 :
// CHECK-NEXT: llvm.load
// CHECK-NEXT: llvm.call @next_0(
// CHECK: llvm.mlir.global internal @seed_1(1 : i32)
// CHECK: llvm.func internal @next_0(
// CHECK-NOT: @seed_0
module {
  llvm.mlir.global internal @seed(42 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.func @next(%x: i32) -> i32 {
    llvm.return %x : i32
  }
  llvm.func @rand() -> i32
  llvm.func @main() -> !llvm.ptr {
    %r = llvm.call @rand() : () -> i32
    %n = llvm.call @next(%r) : (i32) -> i32
    %p = llvm.mlir.addressof @seed : !llvm.ptr
    llvm.return %p : !llvm.ptr
  }
}

// -----

// A program declaration never binds to a library static of the same name.

// CHECK-LABEL: module {
// CHECK: llvm.func @next(i32) -> i32
// CHECK-NOT: internal @next
module {
  llvm.func @next(i32) -> i32
  llvm.func @main(%x: i32) -> i32 {
    %n = llvm.call @next(%x) : (i32) -> i32
    llvm.return %n : i32
  }
}

// -----

// Unresolved references are not an error: intrinsic declarations of the
// program stay declarations, and a pulled definition brings the declarations
// of its library for symbols that nobody defines.

// CHECK-LABEL: module {
// CHECK: llvm.func @__vrc_opencl_get_global_id(i32) -> i32
// CHECK: llvm.func @main(
// CHECK: llvm.func internal @abort()
// CHECK-NEXT: llvm.call @__vrc_opencl_trap()
// CHECK: llvm.func @__vrc_opencl_trap()
module {
  llvm.func @__vrc_opencl_get_global_id(i32) -> i32
  llvm.func @abort()
  llvm.func @main(%x: i32) -> i32 {
    %id = llvm.call @__vrc_opencl_get_global_id(%x) : (i32) -> i32
    llvm.call @abort() : () -> ()
    llvm.return %id : i32
  }
}

// -----

// Object linking, checked by the OBJECT run without libraries (the archive
// run links this case too, and has nothing to pull for it).
//
// A recovered Host library that udonclc nests in the Host, marked
// `udoncl.host_library`, is merged into it: its definition of a function
// the Host declares replaces the declaration, its declaration of a function
// the Host defines is dropped, its other symbols and the module attributes
// the Host does not have are appended, and the library module is gone.

// OBJECT: module attributes {udoncl.host = "host", udoncl.runtime = "runtime"} {
// OBJECT-NOT: module
// OBJECT-NOT: func.func private @clCreateKernel
// OBJECT-LABEL: func.func @initialize() -> i32
// OBJECT: call @clCreateKernel(%{{.*}}) : (i32) -> i32
// OBJECT-LABEL: func.func @host_helper(
// OBJECT-NOT: func.func private @host_helper
// OBJECT-LABEL: func.func @clCreateKernel(
// OBJECT: call @host_helper(%{{.*}}) : (i32) -> i32
// OBJECT: call @runtime_only(%{{.*}}) : (i32) -> i32
// OBJECT-LABEL: func.func private @runtime_only(
// OBJECT-NOT: udoncl.host_library
module attributes {udoncl.host = "host"} {
  func.func private @clCreateKernel(i32) -> i32
  func.func @initialize() -> i32 {
    %one = arith.constant 1 : i32
    %kernel = call @clCreateKernel(%one) : (i32) -> i32
    return %kernel : i32
  }
  func.func @host_helper(%value: i32) -> i32 {
    return %value : i32
  }
  module attributes {udoncl.host_library, udoncl.host = "library",
                     udoncl.runtime = "runtime"} {
    func.func private @host_helper(i32) -> i32
    func.func @clCreateKernel(%value: i32) -> i32 {
      %helped = call @host_helper(%value) : (i32) -> i32
      %result = call @runtime_only(%helped) : (i32) -> i32
      return %result : i32
    }
    func.func private @runtime_only(%value: i32) -> i32 {
      return %value : i32
    }
  }
}
