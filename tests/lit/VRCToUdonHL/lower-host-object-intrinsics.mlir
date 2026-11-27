// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-host-object-intrinsics %s | %FileCheck %s

// The Host object intrinsics of udoncl/string.h, udoncl/array.h and
// udoncl/debug.h are recognized by name and become UdonHL operations or
// Udon extern calls; their declarations are removed.

// CHECK-LABEL: func.func @objects(
// CHECK-SAME: %[[TEXT:[^:]+]]: !udonhl.ptr<200>, %[[ARRAY:[^:]+]]: !udonhl.ptr<201>, %[[INDEX:[^:]+]]: i32
// CHECK-NEXT: %[[LENGTH:.+]] = "udonhl.string_length"(%[[TEXT]])
// CHECK-NEXT: %[[UNIT:.+]] = "udonhl.string_code_unit"(%[[TEXT]], %[[INDEX]])
// CHECK-NEXT: %[[SIZE:.+]] = "udonhl.i32_array_length"(%[[ARRAY]])
// CHECK-NEXT: %[[ELEMENT:.+]] = "udonhl.i32_array_get"(%[[ARRAY]], %[[INDEX]])
// CHECK-NEXT: "udonhl.i32_array_set"(%[[ARRAY]], %[[INDEX]], %[[UNIT]])
func.func private @udonStringLength(!udonhl.ptr<200>) -> i32
func.func private @udonStringCodeUnitAt(!udonhl.ptr<200>, i32) -> i32
func.func private @udonInt32ArrayLength(!udonhl.ptr<201>) -> i32
func.func private @udonInt32ArrayGet(!udonhl.ptr<201>, i32) -> i32
func.func private @udonInt32ArraySet(!udonhl.ptr<201>, i32, i32)
func.func @objects(%text: !udonhl.ptr<200>, %array: !udonhl.ptr<201>, %index: i32) -> i32 {
  %length = func.call @udonStringLength(%text) : (!udonhl.ptr<200>) -> i32
  %unit = func.call @udonStringCodeUnitAt(%text, %index) : (!udonhl.ptr<200>, i32) -> i32
  %size = func.call @udonInt32ArrayLength(%array) : (!udonhl.ptr<201>) -> i32
  %element = func.call @udonInt32ArrayGet(%array, %index) : (!udonhl.ptr<201>, i32) -> i32
  func.call @udonInt32ArraySet(%array, %index, %unit) : (!udonhl.ptr<201>, i32, i32) -> ()
  %sum = arith.addi %length, %size : i32
  %total = arith.addi %sum, %element : i32
  return %total : i32
}

// udonStringFromUtf16 reads C memory into a new System.String, and the
// Debug.Log intrinsics call the UnityEngine.Debug externs with it as their
// System.Object message.
// CHECK-LABEL: func.func @log(
// CHECK-SAME: %[[UNITS:[^:]+]]: !udonhl.ptr<0>, %[[COUNT:[^:]+]]: i32
// CHECK-NEXT: %[[MESSAGE:.+]] = udonhl.string_from_utf16 %[[UNITS]], %[[COUNT]] : !udonhl.ptr<0> -> !udonhl.ptr<200>
// CHECK-NEXT: udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%[[MESSAGE]]) : (!udonhl.ptr<200>) -> ()
// CHECK-NEXT: udonhl.extern_call "UnityEngineDebug.__LogWarning__SystemObject__SystemVoid"(%[[MESSAGE]]) : (!udonhl.ptr<200>) -> ()
// CHECK-NEXT: udonhl.extern_call "UnityEngineDebug.__LogError__SystemObject__SystemVoid"(%[[MESSAGE]]) : (!udonhl.ptr<200>) -> ()
// CHECK-NEXT: return %[[MESSAGE]]
func.func private @udonStringFromUtf16(!udonhl.ptr<0>, i32) -> !udonhl.ptr<200>
func.func private @udonDebugLog(!udonhl.ptr<200>)
func.func private @udonDebugLogWarning(!udonhl.ptr<200>)
func.func private @udonDebugLogError(!udonhl.ptr<200>)
func.func @log(%units: !udonhl.ptr<0>, %count: i32) -> !udonhl.ptr<200> {
  %message = func.call @udonStringFromUtf16(%units, %count) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<200>
  func.call @udonDebugLog(%message) : (!udonhl.ptr<200>) -> ()
  func.call @udonDebugLogWarning(%message) : (!udonhl.ptr<200>) -> ()
  func.call @udonDebugLogError(%message) : (!udonhl.ptr<200>) -> ()
  return %message : !udonhl.ptr<200>
}

// udoncl/raw_memory.h hands the raw heap to externs as an int array and
// names the word of it that holds a 4-byte aligned C address.
// CHECK-LABEL: func.func @raw_memory(
// CHECK-SAME: %[[POINTER:[^:]+]]: !udonhl.ptr<0>
// CHECK-NEXT: %[[HEAP:.+]] = udonhl.raw_memory_array : !udonhl.ptr<201>
// CHECK-NEXT: %[[WORD:.+]] = udonhl.raw_word_index %[[POINTER]] : !udonhl.ptr<0>
// CHECK-NEXT: %[[LENGTH:.+]] = "udonhl.i32_array_length"(%[[HEAP]])
func.func private @udonRawMemoryArray() -> !udonhl.ptr<201>
func.func private @udonRawMemoryWordIndex(!udonhl.ptr<0>) -> i32
func.func @raw_memory(%pointer: !udonhl.ptr<0>) -> i32 {
  %heap = func.call @udonRawMemoryArray() : () -> !udonhl.ptr<201>
  %word = func.call @udonRawMemoryWordIndex(%pointer) : (!udonhl.ptr<0>) -> i32
  %length = func.call @udonInt32ArrayLength(%heap) : (!udonhl.ptr<201>) -> i32
  %sum = arith.addi %word, %length : i32
  return %sum : i32
}

// CHECK-NOT: func.func private @udon

// -----

func.func private @udonStringFromUtf16(!udonhl.ptr<200>, i32) -> !udonhl.ptr<200>
func.func @wrong_units(%text: !udonhl.ptr<200>, %count: i32) -> !udonhl.ptr<200> {
  // expected-error @+1 {{Udon Host object intrinsic has incompatible types}}
  %copy = func.call @udonStringFromUtf16(%text, %count) : (!udonhl.ptr<200>, i32) -> !udonhl.ptr<200>
  return %copy : !udonhl.ptr<200>
}

// -----

func.func private @udonDebugLog(i32)
func.func @wrong_message(%value: i32) {
  // expected-error @+1 {{Udon Host object intrinsic has incompatible types}}
  func.call @udonDebugLog(%value) : (i32) -> ()
  return
}

// -----

func.func private @udonDebugLog(!udonhl.ptr<200>, i32)
func.func @extra_operand(%text: !udonhl.ptr<200>, %value: i32) {
  // expected-error @+1 {{malformed Udon Host object intrinsic signature}}
  func.call @udonDebugLog(%text, %value) : (!udonhl.ptr<200>, i32) -> ()
  return
}

// -----

func.func private @udonRawMemoryWordIndex(!udonhl.ptr<201>) -> i32
func.func @object_word(%array: !udonhl.ptr<201>) -> i32 {
  // expected-error @+1 {{Udon Host object intrinsic has incompatible types}}
  %word = func.call @udonRawMemoryWordIndex(%array) : (!udonhl.ptr<201>) -> i32
  return %word : i32
}
