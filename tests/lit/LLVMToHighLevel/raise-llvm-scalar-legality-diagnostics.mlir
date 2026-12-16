// RUN: %vrc-opt --vrc-raise-llvm-to-scalar --split-input-file --verify-diagnostics %s

module {
  // expected-error@+1 {{cannot raise llvm.func: pointer/aggregate ABI requires memory/provenance recovery}}
  llvm.func @pointer(%p: !llvm.ptr) { llvm.return }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.udiv: poison-generating flag has no implemented mapping}}
  llvm.func @exact(%a: i32, %b: i32) -> i32 { %r = llvm.udiv exact %a, %b : i32 llvm.return %r : i32 }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.or: poison-generating flag has no implemented mapping}}
  llvm.func @disjoint(%a: i32, %b: i32) -> i32 { %r = llvm.or disjoint %a, %b : i32 llvm.return %r : i32 }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.zext: poison-generating flag has no implemented mapping}}
  llvm.func @negative(%a: i8) -> i32 { %r = llvm.zext nneg %a : i8 to i32 llvm.return %r : i32 }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.mlir.poison: unsupported semantics; memory, calls, poison and GPU recovery are pending}}
  llvm.func @poison() -> i32 { %r = llvm.mlir.poison : i32 llvm.return %r : i32 }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.fadd: fast-math recovery is pending}}
  llvm.func @fast(%a: f32, %b: f32) -> f32 { %r = llvm.fadd %a, %b {fastmathFlags = #llvm.fastmath<fast>} : f32 llvm.return %r : f32 }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.func: variadic ABI recovery is pending}}
  llvm.func @vararg(...)
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.func: only C calling convention is proven; OpenCL GPU/ABI recovery is pending}}
  llvm.func fastcc @abi() { llvm.return }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.func: ABI argument/result attributes require explicit recovery}}
  llvm.func @attrs(%a: i32 {llvm.signext}) { llvm.return }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.func: target/passthrough function attributes are not proven}}
  llvm.func @target(%a: i32) attributes {passthrough = [["target-cpu", "x86-64"]]} { llvm.return }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.call: unproven instruction attribute on scalar call}}
  llvm.func @callee() llvm.func @caller() { llvm.call @callee() {unproven = true} : () -> () llvm.return }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.func: pointer/aggregate ABI requires memory/provenance recovery}}
  llvm.func @vector(%a: vector<4xi32>) { llvm.return }
}

// -----

module {
  // expected-error@+1 {{cannot raise llvm.add: unproven instruction attribute 'unproven'}}
  llvm.func @unknown(%a: i32) -> i32 { %r = llvm.add %a, %a {unproven = true} : i32 llvm.return %r : i32 }
}
