// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: name = "__0_Add"
// CHECK-DAG: name = "__0_RefOutCall"
// CHECK-DAG: name = "__0_left__param"
// CHECK-DAG: name = "__0_right__param"
// CHECK-DAG: name = "__0___0_Add__ret"
// CHECK-DAG: name = "__0_value__param"
// CHECK-DAG: name = "__0_copy__param"
// CHECK-DAG: name = "__0___0_RefOutCall__ret"

module {
  func.func @c_add(%left: i32, %right: i32) -> i32 attributes {
    vrc.export_id = 1 : i32,
    vrc.public_name = "Add",
    vrc.parameter_names = ["left", "right"]
  } {
    %sum = arith.addi %left, %right : i32
    return %sum : i32
  }
  func.func @c_ref_out(%value: i32, %copy: i32) -> i32 attributes {
    vrc.export_id = 2 : i32,
    vrc.public_name = "RefOutCall",
    vrc.parameter_names = ["value", "copy"]
  } {
    return %value : i32
  }
}
