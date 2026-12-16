// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-host-device-to-native %s | %FileCheck %s

// CHECK-LABEL: func.func @scratch()
// CHECK: %[[ID:.*]] = arith.constant 42 : i32
// CHECK: %[[SIZE:.*]] = arith.constant 24 : i32
// CHECK: %[[TOKEN:.*]] = call @__vrc_native_device_sequence_scratch(%[[ID]], %[[SIZE]]) : (i32, i32) -> i32
// CHECK: return %[[TOKEN]] : i32
func.func @scratch() -> i32 {
  %scratch = "vrc.assigned_buffer"() {resource_id = 42 : i32, texture_id = 7 : i32, capacity_bytes = 24 : i64, format = "rgba8_unorm", vrc.opencl_dispatch_scratch} : () -> !vrc.buffer
  %token = builtin.unrealized_conversion_cast %scratch : !vrc.buffer to i32
  return %token : i32
}

// -----

func.func @unity_only() -> i32 {
  // expected-error @below {{unsupported Native Host Device operation}}
  %assigned = "vrc.assigned_buffer"() {resource_id = 42 : i32, texture_id = 7 : i32, capacity_bytes = 24 : i64, format = "rgba8_unorm"} : () -> !vrc.buffer
  %token = builtin.unrealized_conversion_cast %assigned : !vrc.buffer to i32
  return %token : i32
}
