// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// The SystemInt64 shift externs take a SystemInt32 amount, but an i64 arith
// shift has an i64 amount. The Udon heap is typed, so the amount slot must be
// a SystemInt32: a constant amount is a SystemInt32 literal, and any other
// amount is converted. An amount of 64 or more makes the LLVM shift poison,
// so the range-checked SystemConvert.ToInt32 never throws on a defined
// execution.

// CHECK-DAG: {initial = "3", name = "[[THREE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}

// CHECK: udonasm.push "__0_arg0__param"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.extern "SystemInt64.__op_LeftShift__SystemInt64_SystemInt32__SystemInt64"
func.func @constant_amount(%value: i64) -> i64 attributes {vrc.export_id = 1 : i32} {
  %three = arith.constant 3 : i64
  %shifted = arith.shli %value, %three : i64
  return %shifted : i64
}

// CHECK: udonasm.push "{{__[0-9]+_arg1__param}}"
// CHECK-NEXT: udonasm.push "__vrc_i64_shift_amount"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToInt32__SystemInt64__SystemInt32"
// CHECK-NEXT: udonasm.push "{{__[0-9]+_arg0__param}}"
// CHECK-NEXT: udonasm.push "__vrc_i64_shift_amount"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.extern "SystemInt64.__op_RightShift__SystemInt64_SystemInt32__SystemInt64"
func.func @variable_amount(%value: i64, %amount: i64) -> i64 attributes {vrc.export_id = 2 : i32} {
  %shifted = arith.shrsi %value, %amount : i64
  return %shifted : i64
}
