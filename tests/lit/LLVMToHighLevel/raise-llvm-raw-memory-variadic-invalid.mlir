// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-raise-llvm-raw-memory %s

// vrc-lower-host-variadics lowers Host varargs before the raise. A variadic
// function that reaches it would lose its `...`, so it is rejected, as are
// a variadic call and the va_* operations.
module {
  // expected-error @below {{cannot recover raw memory for llvm.func: the variadic function 'ignore' must be lowered by vrc-lower-host-variadics first}}
  llvm.func @ignore(%n: i32, ...) -> i32 {
    llvm.return %n : i32
  }
}

// -----

module {
  // expected-error @below {{cannot recover raw memory for llvm.func: the variadic function 'f' must be lowered by vrc-lower-host-variadics first}}
  llvm.func @f(i32, ...) -> i32
  llvm.func @g(%n: i32) -> i32 {
    // expected-error @below {{cannot recover raw memory for llvm.call: a variadic call must be lowered by vrc-lower-host-variadics first}}
    %r = llvm.call @f(%n, %n) vararg(!llvm.func<i32 (i32, ...)>) : (i32, i32) -> i32
    llvm.return %r : i32
  }
}

// -----

module {
  llvm.func @g(%list: !llvm.ptr) -> i32 {
    // expected-error @below {{cannot recover raw memory for llvm.va_arg: va_list operations must be lowered by vrc-lower-host-variadics first}}
    %r = llvm.va_arg %list : (!llvm.ptr) -> i32
    llvm.return %r : i32
  }
}
