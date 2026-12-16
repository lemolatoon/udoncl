// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=initial = "4294967296"' < %t

// CHECK-DAG: SystemConvert.__ToInt64__SystemInt32__SystemInt64
// CHECK-DAG: SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean
// CHECK-DAG: SystemInt64.__op_Addition__SystemInt64_SystemInt64__SystemInt64
// CHECK-DAG: SystemInt64.__op_LeftShift__SystemInt64_SystemInt32__SystemInt64
// CHECK-DAG: udonasm.jump_if_false

module attributes {vrc.host_stage = "udonhl"} {
  func.func @wide_zero_extend(%value: i32) -> i64 attributes {
    vrc.export_id = 1 : i32
  } {
    %result = arith.extui %value : i32 to i64
    return %result : i64
  }
}
