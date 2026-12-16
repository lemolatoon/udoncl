// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32' < %t

// CHECK-DAG: udonasm.jump_if_false

module attributes {vrc.host_stage = "udonhl"} {
  func.func @both(%lhs: i1, %rhs: i1) -> i1 attributes {
    vrc.export_id = 1 : i32
  } {
    %result = arith.andi %lhs, %rhs : i1
    return %result : i1
  }
}
