// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-host-variadics %s

// A structure read by value has no slot: Clang reads it through a pointer.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @f(%n: i32, ...) -> i32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %ap = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.intr.vastart %ap : !llvm.ptr
    // expected-error @below {{cannot lower llvm.va_arg of '!llvm.struct<(i32, i32)>': a Host variadic slot holds an integer of at most 64 bits, a float, a double or a pointer}}
    %s = llvm.va_arg %ap : (!llvm.ptr) -> !llvm.struct<(i32, i32)>
    llvm.return %n : i32
  }
}

// -----

// A variadic argument of a type without a slot.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @f(i32, ...) -> i32
  llvm.func @g(%n: i32, %v: vector<2xi32>) -> i32 {
    // expected-error @below {{cannot pass variadic argument 1 of type 'vector<2xi32>': a Host variadic slot holds an integer of at most 64 bits, a float, a double or a pointer}}
    %r = llvm.call @f(%n, %v) vararg(!llvm.func<i32 (i32, ...)>) : (i32, vector<2xi32>) -> i32
    llvm.return %r : i32
  }
}

// -----

// A Udon object (udon_string_t) is not raw memory and cannot be stored into
// the va stack.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @f(i32, ...) -> i32
  llvm.func @g(%n: i32, %s: !llvm.ptr<200>) -> i32 {
    // expected-error @below {{cannot pass variadic argument 1 of type '!llvm.ptr<200>': a Host variadic slot holds an integer of at most 64 bits, a float, a double or a pointer}}
    %r = llvm.call @f(%n, %s) vararg(!llvm.func<i32 (i32, ...)>) : (i32, !llvm.ptr<200>) -> i32
    llvm.return %r : i32
  }
}

// -----

// va_start outside a variadic function has no variadic arguments.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @f(%ap: !llvm.ptr) {
    // expected-error @below {{va_start outside a variadic function}}
    llvm.intr.vastart %ap : !llvm.ptr
    llvm.return
  }
}

// -----

// The slots assume the 32-bit pointers of the SPIR Host.
// expected-error @below {{Host variadics require 32-bit pointers}}
module {
  llvm.func @f(i32, ...) -> i32
}

// -----

// The Host has no double values: a double variadic argument is a promoted
// float, a constant or a double variadic argument passed on.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @f(i32, ...) -> i32
  llvm.func @g(%n: i32) -> i32 {
    %d = llvm.sitofp %n : i32 to f64
    // expected-error @below {{cannot pass variadic argument 1 of type 'f64': the Host has no double values, so a double variadic argument must be a float promoted to double, a double constant or a double variadic argument}}
    %r = llvm.call @f(%n, %d) vararg(!llvm.func<i32 (i32, ...)>) : (i32, f64) -> i32
    llvm.return %r : i32
  }
}

// -----

// A va_arg double can only be truncated to float, bitcast to its i64 bits
// or passed on as a variadic argument.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @f(%n: i32, ...) -> i32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %ap = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.intr.vastart %ap : !llvm.ptr
    // expected-error @below {{va_arg of a double is used as a double value, which the Host does not have: it can only be truncated to float, bitcast to i64 or passed on as a variadic argument}}
    %d = llvm.va_arg %ap : (!llvm.ptr) -> f64
    %r = llvm.fptosi %d : f64 to i32
    llvm.return %r : i32
  }
}
