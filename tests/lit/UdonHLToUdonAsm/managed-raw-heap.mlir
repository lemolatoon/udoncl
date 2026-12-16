// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=udonhl.memcpy' '--implicit-check-not=__vrc_raw_memcpy_counter' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t

// CHECK: {{^}}
// CHECK1-COUNT-4: SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid
// CHECK1-NOT: SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid

module {
  "udonhl.global"() <{sym_name = "handle", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @raw_roundtrip() -> i32 attributes {vrc.export_id = 1 : i32} {
    %address = udonhl.address_of @handle : !udonhl.ptr<0>
    %value = arith.constant 305419896 : i32
    "udonhl.store"(%value, %address) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %loaded = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    return %loaded : i32
  }
  func.func @raw_float() -> f32 attributes {vrc.export_id = 2 : i32} {
    %bytes = arith.constant 4 : i32
    %pointer = "udonhl.alloca"(%bytes) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %value = arith.constant 1.25 : f32
    "udonhl.store"(%value, %pointer) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    %loaded = "udonhl.load"(%pointer) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> f32
    return %loaded : f32
  }
  func.func @raw_memcpy(%dynamic_size: i32) -> i32 attributes {vrc.export_id = 3 : i32} {
    %source_bytes = arith.constant 4 : i32
    %source = "udonhl.alloca"(%source_bytes) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %destination_bytes = arith.constant 4 : i32
    %destination = "udonhl.alloca"(%destination_bytes) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %value = arith.constant 270544960 : i32
    "udonhl.store"(%value, %source) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    "udonhl.memcpy"(%destination, %source, %dynamic_size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    "udonhl.memcpy"(%source, %destination, %source_bytes) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    %copied = "udonhl.load"(%destination) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    return %copied : i32
  }
  func.func @raw_i64() -> i64 attributes {vrc.export_id = 4 : i32} {
    %bytes = arith.constant 8 : i32
    %pointer = "udonhl.alloca"(%bytes) <{alignment = 8 : i64}> : (i32) -> !udonhl.ptr<0>
    %value = arith.constant 72623859790382856 : i64
    "udonhl.store"(%value, %pointer) <{alignment = 8 : i64}> : (i64, !udonhl.ptr<0>) -> ()
    %loaded = "udonhl.load"(%pointer) <{alignment = 8 : i64}> : (!udonhl.ptr<0>) -> i64
    return %loaded : i64
  }
  func.func @raw_memset_zero() -> i32 attributes {vrc.export_id = 5 : i32} {
    %bytes = arith.constant 4 : i32
    %pointer = "udonhl.alloca"(%bytes) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %zero = arith.constant 0 : i8
    "udonhl.memset"(%pointer, %zero, %bytes) : (!udonhl.ptr<0>, i8, i32) -> ()
    %loaded = "udonhl.load"(%pointer) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    return %loaded : i32
  }
  func.func @raw_memset_nonzero() -> i32 attributes {vrc.export_id = 6 : i32} {
    %bytes = arith.constant 4 : i32
    %pointer = "udonhl.alloca"(%bytes) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %byte = arith.constant 127 : i8
    "udonhl.memset"(%pointer, %byte, %bytes) : (!udonhl.ptr<0>, i8, i32) -> ()
    %loaded = "udonhl.load"(%pointer) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    return %loaded : i32
  }
  func.func @raw_bool() -> i1 attributes {vrc.export_id = 7 : i32} {
    %bytes = arith.constant 1 : i32
    %pointer = "udonhl.alloca"(%bytes) <{alignment = 1 : i64}> : (i32) -> !udonhl.ptr<0>
    %value = arith.constant true
    "udonhl.store"(%value, %pointer) <{alignment = 1 : i64}> : (i1, !udonhl.ptr<0>) -> ()
    %loaded = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i1
    return %loaded : i1
  }
  func.func @raw_i64_packed() -> i64 attributes {vrc.export_id = 8 : i32} {
    %bytes = arith.constant 8 : i32
    %pointer = "udonhl.alloca"(%bytes) <{alignment = 1 : i64}> : (i32) -> !udonhl.ptr<0>
    %value = arith.constant 72623859790382856 : i64
    "udonhl.store"(%value, %pointer) <{alignment = 1 : i64}> : (i64, !udonhl.ptr<0>) -> ()
    %loaded = "udonhl.load"(%pointer) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i64
    return %loaded : i64
  }
}
