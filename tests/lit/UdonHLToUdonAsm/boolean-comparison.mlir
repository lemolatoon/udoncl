// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=SystemInt32.__op_Inequality__' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t

// CHECK: {{^}}
// CHECK1-COUNT-5: udonasm.jump_if_false

module {
  func.func @compare(%left: i1, %right: i1) -> i1 attributes {
    vrc.export_id = 7 : i32,
    vrc.parameter_names = ["left", "right"],
    vrc.public_name = "Compare"
  } {
    %different = arith.cmpi ne, %left, %right : i1
    %same = arith.cmpi eq, %left, %right : i1
    %result = arith.andi %different, %same : i1
    return %result : i1
  }
}
