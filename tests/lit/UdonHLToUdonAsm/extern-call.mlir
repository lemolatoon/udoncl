// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// udonhl.extern_call pushes each operand's slot in order, then the result
// slot if there is one, then calls the extern.

// CHECK-LABEL: udonasm
// CHECK: udonasm.push "__0_arg0__param"
// CHECK-NEXT: udonasm.push "[[ROOT:[^"]+]]"
// CHECK-NEXT: udonasm.extern "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"
// CHECK-NEXT: udonasm.push "[[ROOT]]"
// CHECK-NEXT: udonasm.push "__0___0_root__ret"
// CHECK-NEXT: udonasm.copy
func.func @root(%x: f32) -> f32 attributes {vrc.export_id = 1 : i32} {
  %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
  return %r : f32
}

// CHECK: udonasm.push "__1_arg0__param"
// CHECK-NEXT: udonasm.push "__{{[0-9]+}}_arg1__param"
// CHECK-NEXT: udonasm.push "[[MAX:[^"]+]]"
// CHECK-NEXT: udonasm.extern "UnityEngineMathf.__Max__SystemInt32_SystemInt32__SystemInt32"
// A call without operands pushes only its result slot, and a call without a
// result pushes only its operands. Neither is dropped although the first
// result is unused.
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.extern "UnityEngineTime.__get_frameCount__SystemInt32"
// CHECK-NEXT: udonasm.push "[[MAX]]"
// CHECK-NEXT: udonasm.extern "UnityEngineRandom.__InitState__SystemInt32__SystemVoid"
func.func @seed(%a: i32, %b: i32) attributes {vrc.export_id = 2 : i32} {
  %max = udonhl.extern_call "UnityEngineMathf.__Max__SystemInt32_SystemInt32__SystemInt32"(%a, %b) : (i32, i32) -> i32
  %frame = udonhl.extern_call "UnityEngineTime.__get_frameCount__SystemInt32"() : () -> i32
  udonhl.extern_call "UnityEngineRandom.__InitState__SystemInt32__SystemVoid"(%max) : (i32) -> ()
  return
}
