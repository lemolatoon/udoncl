// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: name = "__vrc_shared_r_SystemInt32_0"
// CHECK-DAG: name = "__vrc_shared_r_SystemInt32_1"
// CHECK-DAG: name = "__vrc_shared_r_SystemInt32_2"
// CHECK-DAG: name = "__vrc_shared_r_SystemInt32_3"

module attributes {vrc.async_stage = "udon-static-v1"} {
  func.func @run(%left: i32, %right: i32) -> i32 attributes {
    vrc.export_id = 2 : i32,
    vrc.parameter_names = ["left", "right"],
    vrc.public_name = "RunParallel"
  } {
    %zero = arith.constant 0 : i32
    %left_copy = arith.addi %left, %zero : i32
    %right_copy = arith.addi %right, %zero : i32
    %result = func.call @select_right(%left_copy, %right_copy) : (i32, i32) -> i32
    return %result : i32
  }
  func.func private @select_right(%left: i32, %right: i32) -> i32 {
    return %right : i32
  }
}
