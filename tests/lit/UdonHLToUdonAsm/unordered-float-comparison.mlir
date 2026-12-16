// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: SystemSingle.__op_Inequality__SystemSingle_SystemSingle__SystemBoolean

module attributes {vrc.host_stage = "udonhl"} {
  func.func @is_nan_or_different(%lhs: f32, %rhs: f32) -> i1 attributes {
    vrc.export_id = 1 : i32
  } {
    %result = arith.cmpf une, %lhs, %rhs : f32
    return %result : i1
  }
}
