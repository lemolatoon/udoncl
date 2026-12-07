// RUN: not %vrc-opt --vrc-raise-llvm-to-scalar %s 2>&1 | %FileCheck %s --check-prefix=DEFAULT
// RUN: %vrc-opt --vrc-raise-llvm-to-scalar=portable-i32-bitwise %s | %FileCheck %s

// These are the retained function attributes and body from a Rust bitflags
// export. Recover the same SSA operations and retain the source attributes.
// DEFAULT: cannot raise llvm.func: unproven function attribute 'target_cpu'
// CHECK-LABEL: func.func @toggle_mode(
// CHECK-SAME: vrc.llvm_function = {
// CHECK-SAME: llvm.range = #llvm.constant_range<i32, 0, 8>
// CHECK-SAME: target_cpu = "x86-64"
// CHECK: arith.andi
// CHECK-NEXT: arith.xori
// CHECK-NEXT: return
llvm.func unnamed_addr @toggle_mode(%mode: i32 {llvm.noundef})
    -> (i32 {llvm.noundef, llvm.range = #llvm.constant_range<i32, 0, 8>})
    attributes {dso_local, no_unwind, target_cpu = "x86-64",
      target_features = #llvm.target_features<["+sse", "+sse2"]>,
      passthrough = ["mustprogress", "nofree", "norecurse", "nosync", ["target-cpu", "x86-64"]],
      uwtable_kind = #llvm.uwtableKind<async>, will_return} {
  %mask = llvm.mlir.constant(7 : i32) : i32
  %flag = llvm.mlir.constant(2 : i32) : i32
  %flags = llvm.and %mode, %mask : i32
  %toggled = llvm.xor %flags, %flag : i32
  llvm.return %toggled : i32
}
