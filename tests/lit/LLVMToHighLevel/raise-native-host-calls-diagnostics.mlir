// RUN: %vrc-opt --vrc-raise-native-host-calls --split-input-file --verify-diagnostics %s

// expected-error@+1 {{native Host calls already raised}}
module attributes {vrc.native_host_calls} {}

// -----

module {
  // expected-error@+1 {{native Host adapter requires nonvariadic C functions}}
  llvm.func @vararg(...)
}

// -----

module {
  // expected-error@+1 {{native Host adapter requires nonvariadic C functions}}
  llvm.func fastcc @fast() {
    llvm.return
  }
}

// -----

module {
  // expected-error@+1 {{native Host adapter requires acyclic direct C calls}}
  llvm.func @recursive() {
    llvm.call @recursive() : () -> ()
    llvm.return
  }
}
