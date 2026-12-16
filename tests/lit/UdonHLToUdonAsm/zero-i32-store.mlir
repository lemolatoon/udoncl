// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=__vrc_raw_byte_store_word' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t

// CHECK: {{^}}
// CHECK1-COUNT-1: SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid
// CHECK1-NOT: SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid

module {
  func.func @zero_i32_store() attributes {vrc.export_id = 1 : i32} {
    %size = arith.constant 4 : i32
    %address = "udonhl.alloca"(%size) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %zero = arith.constant 0 : i32
    "udonhl.store"(%zero, %address) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    return
  }
}
