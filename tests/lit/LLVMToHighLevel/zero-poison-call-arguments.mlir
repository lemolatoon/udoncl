// RUN: %vrc-opt --split-input-file --vrc-zero-poison-call-arguments %s | %FileCheck %s

// When every call of an internal function passes the same constant for a
// parameter, Clang's IPSCCP uses the constant in the function and passes
// poison instead (a variadic printf wrapper called with one buffer, for
// example). Poison may be refined to any value, so the argument becomes a
// zero of its type, which the Host recovery raises.

// CHECK-LABEL: llvm.func @caller(
// CHECK-SAME: %[[N:[^:]+]]: i32)
// CHECK-DAG: %[[NULL:.+]] = llvm.mlir.zero : !llvm.ptr
// CHECK-DAG: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-DAG: %[[FLOAT:.+]] = llvm.mlir.constant(0.000000e+00 : f32) : f32
// CHECK-NOT: llvm.mlir.poison
// CHECK: llvm.call @callee(%[[NULL]], %[[ZERO]], %[[FLOAT]], %[[N]])
llvm.func internal @callee(%p: !llvm.ptr, %i: i32, %f: f32, %n: i32) -> i32 {
  llvm.return %n : i32
}
llvm.func @caller(%n: i32) -> i32 {
  %p = llvm.mlir.poison : !llvm.ptr
  %i = llvm.mlir.poison : i32
  %f = llvm.mlir.poison : f32
  %r = llvm.call @callee(%p, %i, %f, %n) : (!llvm.ptr, i32, f32, i32) -> i32
  llvm.return %r : i32
}

// -----

// The fixed and the variadic arguments of a variadic call.

// CHECK-LABEL: llvm.func @variadic_caller(
// CHECK: %[[NULL:.+]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NOT: llvm.mlir.poison
// CHECK: llvm.call @format(%[[NULL]], %[[NULL]]) vararg
llvm.func internal @format(%s: !llvm.ptr, ...) -> i32 {
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.return %0 : i32
}
llvm.func @variadic_caller() -> i32 {
  %p = llvm.mlir.poison : !llvm.ptr
  %r = llvm.call @format(%p, %p) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
  llvm.return %r : i32
}

// -----

// Poison with another use, or of an aggregate type, is left alone.

// CHECK-LABEL: llvm.func @other_uses(
// CHECK: %[[POISON:.+]] = llvm.mlir.poison : i32
// CHECK: llvm.call @sink(%[[POISON]])
// CHECK: llvm.mlir.poison : !llvm.struct<(i32, i32)>
// CHECK: llvm.add %[[POISON]]
llvm.func @sink(i32)
llvm.func @take(!llvm.struct<(i32, i32)>)
llvm.func @other_uses(%a: i32) -> i32 {
  %p = llvm.mlir.poison : i32
  llvm.call @sink(%p) : (i32) -> ()
  %s = llvm.mlir.poison : !llvm.struct<(i32, i32)>
  llvm.call @take(%s) : (!llvm.struct<(i32, i32)>) -> ()
  %r = llvm.add %p, %a : i32
  llvm.return %r : i32
}
