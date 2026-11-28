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

// -----

// A function that calls itself through a pointer: the Host has no
// recursion.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.mlir.global internal @hook() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.addressof @twice : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @twice(%x: i32) -> i32 {
    %h = llvm.mlir.addressof @hook : !llvm.ptr
    %f = llvm.load %h {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    // expected-error @below {{an indirect call makes the Host call graph recursive: twice -> twice; the Host does not support recursion}}
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
}

// -----

// A cycle through a candidate of a dispatcher names the functions of the
// cycle, not the dispatcher. The call of a function through a pointer is
// reported, also when it calls back through a direct call.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.mlir.global internal @hooks() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<2 x ptr> {
    %0 = llvm.mlir.undef : !llvm.array<2 x ptr>
    %1 = llvm.mlir.addressof @leaf : !llvm.ptr
    %2 = llvm.insertvalue %1, %0[0] : !llvm.array<2 x ptr>
    %3 = llvm.mlir.addressof @back : !llvm.ptr
    %4 = llvm.insertvalue %3, %2[1] : !llvm.array<2 x ptr>
    llvm.return %4 : !llvm.array<2 x ptr>
  }
  llvm.func @leaf(%x: i32) -> i32 {
    llvm.return %x : i32
  }
  llvm.func @back(%x: i32) -> i32 {
    %r = llvm.call @middle(%x) : (i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @middle(%x: i32) -> i32 {
    %r = llvm.call @start(%x, %x) : (i32, i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @start(%i: i32, %x: i32) -> i32 {
    %h = llvm.mlir.addressof @hooks : !llvm.ptr
    %p = llvm.getelementptr inbounds %h[0, %i] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<2 x ptr>
    %f = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    // expected-error @below {{an indirect call makes the Host call graph recursive: start -> back -> middle -> start; the Host does not support recursion}}
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
}
