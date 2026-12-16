// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: UnityEngineMathf.__FloorToInt__SystemSingle__SystemInt32
// CHECK-DAG: UnityEngineMathf.__CeilToInt__SystemSingle__SystemInt32

module attributes {vrc.host_stage = "udonhl"} {
  func.func @to_int(%value: f32) -> i32 attributes {
    vrc.export_id = 1 : i32
  } {
    %result = arith.fptosi %value : f32 to i32
    return %result : i32
  }
}
