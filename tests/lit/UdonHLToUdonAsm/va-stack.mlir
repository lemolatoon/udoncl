// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// The va stack is one SystemInt32Array variable, separate from the raw heap,
// of the length `vrc.va_stack_words`. An export creates it with the other
// arrays the program allocates itself; a word of it is one __Get or __Set at
// the index, with no raw-heap address arithmetic.

// CHECK-DAG: {initial = "null", name = "__vrc_va_stack", type = "SystemInt32Array"}
// CHECK-DAG: {initial = "3", name = "__vrc_va_stack_length", type = "SystemInt32"}
// CHECK-NOT: __vrc_raw_heap
// CHECK: udonasm.push "__vrc_va_stack_length"
// CHECK-NEXT: udonasm.push "__vrc_va_stack"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__ctor__SystemInt32__SystemInt32Array"
// CHECK: udonasm.push "__vrc_va_stack"
// CHECK-NEXT: udonasm.push "[[INDEX:[^"]+]]"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.push "__vrc_va_stack"
// CHECK-NEXT: udonasm.push "[[INDEX]]"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__Get__SystemInt32__SystemInt32"
// CHECK-NOT: op_RightShift
// CHECK-NOT: __vrc_raw_heap
module attributes {vrc.va_stack_words = 3 : i32} {
  func.func @round_trip(%value: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %index = arith.constant 2 : i32
    udonhl.va_stack_set %value, [%index] : i32
    %read = udonhl.va_stack_get[%index] : i32
    return %read : i32
  }
}

// -----

// A program without va stack operations has no va stack.
// CHECK-NOT: __vrc_va_stack
module attributes {vrc.va_stack_words = 3 : i32} {
  func.func @plain(%value: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    return %value : i32
  }
}

// -----

// The length comes from the module.
module {
  func.func @unsized(%index: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    // expected-error @below {{a va stack access requires a positive vrc.va_stack_words module attribute}}
    %read = udonhl.va_stack_get[%index] : i32
    return %read : i32
  }
}
