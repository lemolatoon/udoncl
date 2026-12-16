// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=SystemInt32Array.__ctor__SystemInt32__SystemInt32Array' '--implicit-check-not=SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid' '--implicit-check-not=SystemInt32Array.__Get__SystemInt32__SystemInt32' < %t

// CHECK-DAG: version = 3 : i64
// CHECK-DAG: minimum_simultaneous_registers = 3 : i64
// CHECK-DAG: scalar_register_budget = 3 : i64

module attributes {
  vrc.async_stage = "udon-static-v1",
  vrc.host_stage = "udonhl",
  vrc.scalar_register_budget = 1 : i32
} {
  func.func @spill(%left: i32, %right: i32) -> i32 attributes {
    vrc.export_id = 1 : i32
  } {
    %zero = arith.constant 0 : i32
    %left_copy = arith.addi %left, %zero : i32
    %right_copy = arith.addi %right, %zero : i32
    %result = arith.addi %left_copy, %right_copy : i32
    return %result : i32
  }
}
