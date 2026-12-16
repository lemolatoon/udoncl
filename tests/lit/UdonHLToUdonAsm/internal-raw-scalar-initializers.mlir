// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: SystemInt32Array.__ctor__SystemInt32__SystemInt32Array
// CHECK-DAG: SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid

module {
  "udonhl.global"() <{sym_name = "one", storage_type = i64, initial_value = 1 : i64, linkage = "internal", address_space = 0 : i32, alignment = 8 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "negative", storage_type = i64, initial_value = -2 : i64, linkage = "internal", address_space = 0 : i32, alignment = 8 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "fraction", storage_type = f32, initial_value = 1.500000e+00 : f32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @read_one() -> i64 attributes {vrc.export_id = 1 : i32} {
    %address = udonhl.address_of @one : !udonhl.ptr<0>
    %value = "udonhl.load"(%address) <{alignment = 8 : i64}> : (!udonhl.ptr<0>) -> i64
    return %value : i64
  }
}
