// RUN: %vrc-opt %s | %vrc-opt | %FileCheck %s
// RUN: %vrc-opt --cse --canonicalize %s | %FileCheck %s --check-prefix=EFFECTS

// udonhl.extern_call names a static Udon extern by its signature. It takes
// any number of operands and has zero or one result, each of a type with
// Udon storage.

// CHECK-LABEL: func.func @externs(
// CHECK: %[[ROOT:.+]] = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%{{.+}}) : (f32) -> f32
// CHECK: udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%{{.+}}) : (!udonhl.ptr<200>) -> ()
// CHECK: udonhl.extern_call "SystemArray.__Sort__SystemArray__SystemVoid"(%{{.+}}) : (memref<4xi32>) -> ()
// CHECK: udonhl.extern_call "SystemArray.__Reverse__SystemArray__SystemVoid"(%{{.+}}) : (!udonhl.ptr<201>) -> ()
// CHECK: udonhl.extern_call "UnityEngineTime.__get_frameCount__SystemInt32"() : () -> i32
// CHECK: udonhl.extern_call "UnityEngineMathf.__Max__SystemInt32_SystemInt32__SystemInt32"(%{{.+}}, %{{.+}}) : (i32, i32) -> i32
// CHECK: udonhl.extern_call "SystemConvert.__ToBoolean__SystemInt64__SystemBoolean"(%{{.+}}) : (i64) -> i1

// The operation is conservatively read+write: CSE does not merge the two
// identical calls and DCE keeps unused results.
// EFFECTS-LABEL: func.func @externs(
// EFFECTS-COUNT-2: udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"
// EFFECTS: udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"
// EFFECTS: udonhl.extern_call "UnityEngineTime.__get_frameCount__SystemInt32"
func.func @externs(%x: f32, %message: !udonhl.ptr<200>, %array: memref<4xi32>, %ints: !udonhl.ptr<201>,
                   %a: i32, %b: i32, %wide: i64) -> f32 {
  %root = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
  %again = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
  udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%message) : (!udonhl.ptr<200>) -> ()
  udonhl.extern_call "SystemArray.__Sort__SystemArray__SystemVoid"(%array) : (memref<4xi32>) -> ()
  udonhl.extern_call "SystemArray.__Reverse__SystemArray__SystemVoid"(%ints) : (!udonhl.ptr<201>) -> ()
  %frame = udonhl.extern_call "UnityEngineTime.__get_frameCount__SystemInt32"() : () -> i32
  %max = udonhl.extern_call "UnityEngineMathf.__Max__SystemInt32_SystemInt32__SystemInt32"(%a, %b) : (i32, i32) -> i32
  %flag = udonhl.extern_call "SystemConvert.__ToBoolean__SystemInt64__SystemBoolean"(%wide) : (i64) -> i1
  return %root : f32
}

// An extern stub is an llvm.func body.
// CHECK-LABEL: llvm.func @sqrtf(
// CHECK-NEXT: udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"
llvm.func @sqrtf(%x: f32) -> f32 {
  %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
  llvm.return %r : f32
}

// A stub sees a udon_string_t or udon_int32_array_t as an LLVM pointer in
// its reserved address space (200 or 201) until the Host recovery raises it.
// CHECK-LABEL: llvm.func @log(
// CHECK-NEXT: udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%{{.+}}) : (!llvm.ptr<200>) -> ()
llvm.func @log(%message: !llvm.ptr<200>) {
  udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%message) : (!llvm.ptr<200>) -> ()
  llvm.return
}
// CHECK-LABEL: llvm.func @sort_range(
// CHECK-NEXT: udonhl.extern_call "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"(%{{.+}}, %{{.+}}, %{{.+}}) : (!llvm.ptr<201>, i32, i32) -> ()
llvm.func @sort_range(%array: !llvm.ptr<201>, %index: i32, %length: i32) {
  udonhl.extern_call "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"(%array, %index, %length) : (!llvm.ptr<201>, i32, i32) -> ()
  llvm.return
}
