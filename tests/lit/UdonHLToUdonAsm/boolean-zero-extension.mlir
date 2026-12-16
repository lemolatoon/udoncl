// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=arith.extui' < %t

// CHECK: {{^}}

module attributes {vrc.host_stage = "udonhl"} {
  func.func @zero_extend(%byte: i8, %word: i16) -> i32 attributes {
    vrc.export_id = 1 : i32
  } {
    %byte32 = arith.extui %byte : i8 to i32
    %word32 = arith.extui %word : i16 to i32
    %result = arith.addi %byte32, %word32 : i32
    return %result : i32
  }
}
