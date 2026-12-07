// RUN: %vrc-opt --vrc-raise-llvm-to-scalar=portable-i32-bitwise --split-input-file --verify-diagnostics %s

// A result range must be true for every possible input.
// expected-error @below {{cannot raise llvm.func: cannot prove portable i32 bitwise result range}}
llvm.func @unproven_range(%input: i32) -> (i32 {llvm.range = #llvm.constant_range<i32, 0, 8>}) {
  llvm.return %input : i32
}

// -----

// expected-error @below {{cannot raise llvm.func: target/passthrough function attributes are not proven}}
llvm.func @unproven_target_option(%input: i32) -> i32 attributes {passthrough = [["target-abi", "other"]]} {
  llvm.return %input : i32
}

// -----

// expected-error @below {{cannot raise llvm.func: target/passthrough function attributes are not proven}}
llvm.func @mismatched_target_cpu(%input: i32) -> i32 attributes {target_cpu = "x86-64", passthrough = [["target-cpu", "other"]]} {
  llvm.return %input : i32
}

// -----

// expected-error @below {{cannot raise llvm.func: ABI argument/result attributes require explicit recovery}}
llvm.func @argument_extension(%input: i32 {llvm.signext}) -> i32 {
  llvm.return %input : i32
}

// -----

// expected-error @below {{cannot raise llvm.func: portable i32 bitwise mode requires a single-block i32 leaf}}
llvm.func @non_i32(%input: i64) -> i64 {
  llvm.return %input : i64
}

// -----

// This otherwise supported call cannot enter the target-independent leaf mode.
// expected-error @below {{cannot raise llvm.func: portable i32 bitwise mode requires a single-block i32 leaf}}
llvm.func @non_leaf(%input: i32) -> i32 {
  %out = llvm.call @helper(%input) : (i32) -> i32
  llvm.return %out : i32
}
llvm.func @helper(%input: i32) -> i32 {
  llvm.return %input : i32
}

// -----

llvm.func @poison_flag(%left: i32, %right: i32) -> i32 {
  // expected-error @below {{cannot raise llvm.or: poison-generating flag has no implemented mapping}}
  %out = llvm.or disjoint %left, %right : i32
  llvm.return %out : i32
}
