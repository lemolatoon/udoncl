// Host library for the vrc-link-host-libraries tests (not a test itself).
// Its module attributes must never reach the program.
module attributes {udoncl.library_marker = "libc"} {
  // A public definition with a transitive public dependency.
  llvm.func @strlen(%s: !llvm.ptr) -> i32 {
    %limit = llvm.mlir.constant(-1 : i32) : i32
    %n = llvm.call @strnlen(%s, %limit) : (!llvm.ptr, i32) -> i32
    llvm.return %n : i32
  }
  llvm.func @strnlen(%s: !llvm.ptr, %limit: i32) -> i32 {
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }

  // Never referenced by any program: never copied.
  llvm.func @unused_function() -> i32 {
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }

  // Globals reached through llvm.mlir.addressof, one of them only from the
  // initializer region of another global.
  llvm.mlir.global external @errno(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.func @__errno() -> !llvm.ptr {
    %p = llvm.mlir.addressof @errno : !llvm.ptr
    llvm.return %p : !llvm.ptr
  }
  llvm.mlir.global external constant @stdout_handle() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %p = llvm.mlir.addressof @stdout_buffer : !llvm.ptr
    llvm.return %p : !llvm.ptr
  }
  llvm.mlir.global external @stdout_buffer(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32

  // A default hook definition that a program may override.
  llvm.func @udonlibc_write(%c: i32) -> i32 {
    %failed = llvm.mlir.constant(-7 : i32) : i32
    llvm.return %failed : i32
  }
  llvm.func @putchar(%c: i32) -> i32 {
    %r = llvm.call @udonlibc_write(%c) : (i32) -> i32
    llvm.return %r : i32
  }

  // Statics. @seed_0 is never used, but a renamed static must not take a name
  // the library already uses.
  llvm.mlir.global internal @seed(1 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.mlir.global internal @seed_0(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.func internal @next(%x: i32) -> i32 {
    %step = llvm.mlir.constant(13 : i32) : i32
    %n = llvm.add %x, %step : i32
    llvm.return %n : i32
  }
  llvm.func @rand() -> i32 {
    %p = llvm.mlir.addressof @seed : !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i32
    %n = llvm.call @next(%v) : (i32) -> i32
    llvm.store %n, %p : i32, !llvm.ptr
    llvm.return %n : i32
  }

  // Weak and linkonce_odr definitions are public definitions.
  llvm.func weak @udonlibc_atexit() {
    llvm.return
  }
  llvm.func linkonce_odr @labs(%x: i32) -> i32 {
    %zero = llvm.mlir.constant(0 : i32) : i32
    %negative = llvm.icmp "slt" %x, %zero : i32
    %negated = llvm.sub %zero, %x : i32
    %r = llvm.select %negative, %negated, %x : i1, i32
    llvm.return %r : i32
  }

  // A definition that uses an intrinsic only the library declares.
  llvm.func @__vrc_opencl_trap()
  llvm.func @abort() {
    llvm.call @__vrc_opencl_trap() : () -> ()
    llvm.return
  }

  llvm.func @atoi(%s: !llvm.ptr) -> i32 {
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }

  // Also defined by link-host-libraries-libm.mlir.
  llvm.func @abs(%x: i32) -> i32 {
    llvm.return %x : i32
  }
}
