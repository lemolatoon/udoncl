// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: SystemConvert.__ToSingle__SystemInt32__SystemSingle

module attributes {vrc.host_stage = "udonhl"} {
  func.func @to_float(%value: i32) -> f32 attributes {
    vrc.export_id = 1 : i32
  } {
    %result = arith.sitofp %value : i32 to f32
    return %result : f32
  }
}
