// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-host-function-pointers %s

// A variadic function called through a pointer: the va stack lowering
// would need the variadic signature of every candidate.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @g(%p: !llvm.ptr, %n: i32) -> i32 {
    // expected-error @below {{indirect calls of variadic Host functions are not supported}}
    %r = llvm.call %p(%n, %n) vararg(!llvm.func<i32 (i32, ...)>) : !llvm.ptr, (i32, i32) -> i32
    llvm.return %r : i32
  }
}

// -----

// A function called through its own address with another signature.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @f() {
    llvm.return
  }
  llvm.func @g(%x: i32) -> i32 {
    %p = llvm.mlir.addressof @f : !llvm.ptr
    // expected-error @below {{calls 'f' through a pointer with the signature '!llvm.func<i32 (i32)>', but 'f' has the signature '!llvm.func<void ()>'}}
    %r = llvm.call %p(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
}
