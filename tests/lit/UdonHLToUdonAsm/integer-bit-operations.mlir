// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_LogicalXor__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32

module attributes {vrc.host_stage = "udonhl"} {
  func.func @integer_bits(%value: i32, %shift: i32, %mask: i32) -> i32 attributes {
    vrc.export_id = 1 : i32
  } {
    %left = arith.shli %value, %shift : i32
    %right = arith.shrsi %value, %shift : i32
    %logical = arith.shrui %value, %shift : i32
    %combined = arith.ori %left, %right : i32
    %either = arith.ori %combined, %logical : i32
    %result = arith.xori %either, %mask : i32
    return %result : i32
  }
}
