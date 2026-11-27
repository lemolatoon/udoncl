// RUN: %vrc-opt --sroa --mem2reg --canonicalize --canonicalize --vrc-raise-llvm-memory="allow-raw-fallback=true" --vrc-raise-llvm-raw-memory --vrc-raise-llvm-to-scalar --canonicalize %s | %FileCheck %s

// An extern stub is an llvm.func whose body calls a static Udon extern. The
// Host recovery passes that run after importLLVM raise the stub and its
// caller to func.func and keep the extern call, also when its result is
// unused.

// CHECK-LABEL: func.func @root(
// CHECK: call @sqrtf(
// CHECK-LABEL: func.func private @sqrtf(
// CHECK-SAME: %[[X:.+]]: f32) -> f32
// CHECK-NEXT: %[[R:.+]] = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%[[X]]) : (f32) -> f32
// CHECK-NEXT: return %[[R]] : f32
// CHECK-LABEL: func.func private @seed(
// CHECK-NEXT: udonhl.extern_call "UnityEngineTime.__get_frameCount__SystemInt32"() : () -> i32
// CHECK-NEXT: arith.fptosi
// CHECK-NEXT: udonhl.extern_call "UnityEngineRandom.__InitState__SystemInt32__SystemVoid"
// CHECK-NEXT: return
module {
  llvm.func @root(%x: f32) -> f32 {
    %r = llvm.call @sqrtf(%x) : (f32) -> f32
    llvm.call @seed(%r) : (f32) -> ()
    llvm.return %r : f32
  }
  llvm.func internal @sqrtf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func internal @seed(%x: f32) {
    %unused = udonhl.extern_call "UnityEngineTime.__get_frameCount__SystemInt32"() : () -> i32
    %i = llvm.fptosi %x : f32 to i32
    udonhl.extern_call "UnityEngineRandom.__InitState__SystemInt32__SystemVoid"(%i) : (i32) -> ()
    llvm.return
  }
}
