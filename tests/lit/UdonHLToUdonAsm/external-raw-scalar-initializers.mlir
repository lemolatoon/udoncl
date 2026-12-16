// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK: udonasm.raw_heap_initializer = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, -2, -1, -1, -1, -1, -1, -1, -1, 0, 0, -64, 63>

module attributes {
  vrc.external_raw_heap_initialization
} {
  "udonhl.global"() <{sym_name = "one", storage_type = i64, initial_value = 1 : i64, linkage = "internal", address_space = 0 : i32, alignment = 8 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "negative", storage_type = i64, initial_value = -2 : i64, linkage = "internal", address_space = 0 : i32, alignment = 8 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "fraction", storage_type = f32, initial_value = 1.500000e+00 : f32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @read_one() -> i64 attributes {vrc.export_id = 1 : i32} {
    %address = udonhl.address_of @one : !udonhl.ptr<0>
    %value = "udonhl.load"(%address) <{alignment = 8 : i64}> : (!udonhl.ptr<0>) -> i64
    return %value : i64
  }
}
