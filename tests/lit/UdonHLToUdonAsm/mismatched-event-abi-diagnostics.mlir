// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-diagnostics %s

module {
  // expected-error@+1 {{vrc.udon_event does not match the pinned UdonSharp ABI}}
  func.func @c_add(%left: i32, %right: i32) -> i32 attributes {
    vrc.export_id = 1 : i32,
    vrc.public_name = "Add",
    vrc.parameter_names = ["left", "right"], vrc.udon_event = "Wrong"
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
