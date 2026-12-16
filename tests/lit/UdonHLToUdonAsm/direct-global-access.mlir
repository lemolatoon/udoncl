// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=__vrc_raw_load_i32_scratch_byte' '--implicit-check-not=__vrc_raw_store_i32_scratch_byte' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t
// RUN: %FileCheck %s --check-prefix=CHECK2 < %t

// CHECK: {{^}}
// CHECK1-COUNT-1: SystemInt32Array.__Get__SystemInt32__SystemInt32
// CHECK1-NOT: SystemInt32Array.__Get__SystemInt32__SystemInt32
// CHECK2-COUNT-1: SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid
// CHECK2-NOT: SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid

module {
  "udonhl.global"() <{sym_name = "ordinary_internal_state", storage_type = i32, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @fast_direct_global() -> i32 attributes {vrc.export_id = 1 : i32} {
    %address = udonhl.address_of @ordinary_internal_state : !udonhl.ptr<0>
    %value = arith.constant 42 : i32
    "udonhl.store"(%value, %address) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %result = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    return %result : i32
  }
}
