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
// A udon_string_t or udon_int32_array_t operand of a stub is raised with
// the stub's signature to the UdonHL object pointer, and so is an object
// result.
// CHECK-LABEL: func.func private @sort_range(
// CHECK-SAME: %[[ARRAY:.+]]: !udonhl.ptr<201>, %[[INDEX:.+]]: i32, %[[LENGTH:.+]]: i32)
// CHECK-NEXT: udonhl.extern_call "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"(%[[ARRAY]], %[[INDEX]], %[[LENGTH]]) : (!udonhl.ptr<201>, i32, i32) -> ()
// CHECK-NEXT: return
// CHECK-LABEL: func.func private @concat(
// CHECK-SAME: %[[LEFT:.+]]: !udonhl.ptr<200>, %[[RIGHT:.+]]: !udonhl.ptr<200>) -> !udonhl.ptr<200>
// CHECK-NEXT: %[[JOINED:.+]] = udonhl.extern_call "SystemString.__Concat__SystemString_SystemString__SystemString"(%[[LEFT]], %[[RIGHT]]) : (!udonhl.ptr<200>, !udonhl.ptr<200>) -> !udonhl.ptr<200>
// CHECK-NEXT: udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%[[JOINED]]) : (!udonhl.ptr<200>) -> ()
// CHECK-NEXT: return %[[JOINED]] : !udonhl.ptr<200>
// CHECK-NOT: unrealized_conversion_cast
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
  llvm.func @sorted(%array: !llvm.ptr<201>, %left: !llvm.ptr<200>, %right: !llvm.ptr<200>) -> !llvm.ptr<200> {
    %index = llvm.mlir.constant(1 : i32) : i32
    %length = llvm.mlir.constant(4 : i32) : i32
    llvm.call @sort_range(%array, %index, %length) : (!llvm.ptr<201>, i32, i32) -> ()
    %joined = llvm.call @concat(%left, %right) : (!llvm.ptr<200>, !llvm.ptr<200>) -> !llvm.ptr<200>
    llvm.return %joined : !llvm.ptr<200>
  }
  llvm.func internal @sort_range(%array: !llvm.ptr<201>, %index: i32, %length: i32) {
    udonhl.extern_call "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"(%array, %index, %length) : (!llvm.ptr<201>, i32, i32) -> ()
    llvm.return
  }
  llvm.func internal @concat(%left: !llvm.ptr<200>, %right: !llvm.ptr<200>) -> !llvm.ptr<200> {
    %joined = udonhl.extern_call "SystemString.__Concat__SystemString_SystemString__SystemString"(%left, %right) : (!llvm.ptr<200>, !llvm.ptr<200>) -> !llvm.ptr<200>
    udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%joined) : (!llvm.ptr<200>) -> ()
    llvm.return %joined : !llvm.ptr<200>
  }
}
