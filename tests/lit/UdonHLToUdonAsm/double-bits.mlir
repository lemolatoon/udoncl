// RUN: %vrc-opt --split-input-file --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// The Host has no double storage: a float widened to double travels as the
// i64 bits of the double, and the SystemDouble exists only as one transient
// variable between the two externs of each conversion.

// CHECK-DAG: {initial = "null", name = "__vrc_double_transient", type = "SystemDouble"}
// CHECK: udonasm.push "[[FLOAT:[^"]+]]"
// CHECK-NEXT: udonasm.push "__vrc_double_transient"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToDouble__SystemSingle__SystemDouble"
// CHECK-NEXT: udonasm.push "__vrc_double_transient"
// CHECK-NEXT: udonasm.push "[[BITS:[^"]+]]"
// CHECK-NEXT: udonasm.extern "SystemBitConverter.__DoubleToInt64Bits__SystemDouble__SystemInt64"
// CHECK-NEXT: udonasm.push "[[BITS]]"
// CHECK-NEXT: udonasm.push "__vrc_double_transient"
// CHECK-NEXT: udonasm.extern "SystemBitConverter.__Int64BitsToDouble__SystemInt64__SystemDouble"
// CHECK-NEXT: udonasm.push "__vrc_double_transient"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToSingle__SystemDouble__SystemSingle"
func.func @round_trip(%value: f32) -> f32 attributes {vrc.export_id = 1 : i32} {
  %bits = udonhl.float_to_double_bits %value
  %back = udonhl.double_bits_to_float %bits
  return %back : f32
}
