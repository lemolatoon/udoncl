// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=__op_BitwiseAnd__' '--implicit-check-not=__op_BitwiseOr__' '--implicit-check-not=__op_Multiply__' '--implicit-check-not=__vrc_i64_constant_' '--implicit-check-not=name = "__vrc_raw_load_i64_scratch_bits"' '--implicit-check-not=name = "__vrc_raw_load_i64_scratch_wide"' '--implicit-check-not=name = "__vrc_raw_load_i64_scratch_component"' '--implicit-check-not=name = "__vrc_raw_load_i64_scratch_combined"' '--implicit-check-not=name = "__vrc_raw_store_i64_scratch_bits"' '--implicit-check-not=name = "__vrc_raw_store_i64_scratch_mask"' '--implicit-check-not=name = "__vrc_raw_store_i64_scratch_component"' '--implicit-check-not=name = "__vrc_raw_store_i64_scratch_byte_wide"' '--implicit-check-not=SystemArray.__Copy__SystemArray_SystemInt32_SystemArray_' '--implicit-check-not=udonhl.global' '--implicit-check-not=udonhl.address_of' '--implicit-check-not=udonhl.alloca' '--implicit-check-not=udonhl.load' '--implicit-check-not=udonhl.store' '--implicit-check-not=udonhl.memcpy' < %t

// CHECK-DAG: udonasm.storage_report
// CHECK-DAG: raw_heap_bytes = 49 : i64
// CHECK-DAG: raw_heap_words = 13 : i64
// CHECK-DAG: constant_slots = [
// CHECK-DAG: constant_slot_types = [
// CHECK-DAG: other_slots = [
// CHECK-DAG: other_slot_types = [
// CHECK-DAG: name = "__vrc_raw_heap"
// CHECK-DAG: initial = "13", name = "__vrc_raw_heap_length"
// CHECK-DAG: SystemInt32Array.__ctor__SystemInt32__SystemInt32Array
// CHECK-DAG: SystemInt32Array.__Get__SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid
// CHECK-DAG: SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt64.__op_LeftShift__SystemInt64_SystemInt32__SystemInt64
// CHECK-DAG: SystemInt64.__op_RightShift__SystemInt64_SystemInt32__SystemInt64
// CHECK-DAG: SystemInt64.__op_LogicalAnd__SystemInt64_SystemInt64__SystemInt64
// CHECK-DAG: SystemInt64.__op_LogicalOr__SystemInt64_SystemInt64__SystemInt64
// CHECK-DAG: SystemBitConverter.__SingleToInt32Bits__SystemSingle__SystemInt32
// CHECK-DAG: SystemBitConverter.__Int32BitsToSingle__SystemInt32__SystemSingle
// CHECK-DAG: SystemInt32.__op_Inequality__SystemInt32_SystemInt32__SystemBoolean
// CHECK-DAG: name = "__vrc_raw_load_i64_low"
// CHECK-DAG: name = "__vrc_raw_load_i64_high"
// CHECK-DAG: SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid
// CHECK-DAG: SystemArray.__Clear__SystemArray_SystemInt32_SystemInt32__SystemVoid
// CHECK-DAG: SystemBuffer.__SetByte__SystemArray_SystemInt32_SystemByte__SystemVoid
// CHECK-DAG: name = "__vrc_raw_load_i32_scratch_bits", type = "SystemInt32"
// CHECK-DAG: name = "__vrc_raw_store_i32_scratch_bits", type = "SystemInt32"
// CHECK-DAG: name = "__vrc_i64_scratch_0", type = "SystemInt64"
// CHECK-DAG: name = "__vrc_i64_scratch_1", type = "SystemInt64"
// CHECK-DAG: name = "__vrc_i64_scratch_2", type = "SystemInt64"
// CHECK-DAG: name = "__vrc_i64_scratch_3", type = "SystemInt64"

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
  func.func @raw_memcpy() -> i32 attributes {vrc.export_id = 3 : i32} {
    %source_bytes = arith.constant 4 : i32
    %source = "udonhl.alloca"(%source_bytes) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %destination_bytes = arith.constant 4 : i32
    %destination = "udonhl.alloca"(%destination_bytes) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %value = arith.constant 270544960 : i32
    "udonhl.store"(%value, %source) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    "udonhl.memcpy"(%destination, %source, %source_bytes) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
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
