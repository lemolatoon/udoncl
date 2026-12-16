// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: version = 3 : i64
// CHECK-DAG: minimum_simultaneous_registers = 4 : i64
// CHECK-DAG: scalar_register_budget = 4 : i64

module attributes {
  vrc.async_stage = "udon-static-v1",
  vrc.host_stage = "udonhl",
  vrc.scalar_register_budget = 1 : i32
} {
  func.func @swap(%left: i32, %right: i32) -> i32 attributes {
    vrc.export_id = 9 : i32
  } {
    %zero = arith.constant 0 : i32
    %left_copy = arith.addi %left, %zero : i32
    %right_copy = arith.addi %right, %zero : i32
    cf.br ^bb1(%right_copy, %left_copy : i32, i32)
  ^bb1(%first: i32, %second: i32):
    %result = arith.subi %first, %second : i32
    return %result : i32
  }
}
