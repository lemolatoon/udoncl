// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=__op_Modulus__' < %t

// CHECK-DAG: SystemInt32.__op_Division__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_Multiplication__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__SystemInt32

module attributes {vrc.host_stage = "udonhl"} {
  func.func @remainder(%x: i32, %divisor: i32) -> i32 attributes {
    vrc.export_id = 1 : i32
  } {
    %result = arith.remsi %x, %divisor : i32
    return %result : i32
  }
}
