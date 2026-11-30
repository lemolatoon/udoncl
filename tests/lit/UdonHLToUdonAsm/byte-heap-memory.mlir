// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// A copy with an end in the Byte heap (vrc-place-host-objects) is one
// Buffer.BlockCopy: Byte heap addresses are element indices of the
// SystemByteArray, which are its byte offsets, and raw pointers are byte
// offsets of the SystemInt32Array. BlockCopy copies between a byte[] and an
// int[] little-endian, with memmove semantics within one array. With an
// external initializer the binding sets the Byte heap (a public slot), and
// the program does not create it.

// CHECK-DAG: {initial = "null", name = "__vrc_byte_heap", public, type = "SystemByteArray"}
// CHECK-NOT: SystemByteArray.__ctor__
// CHECK: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[SOURCE:[^"]+]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[DESTINATION:[^"]+]]"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[SOURCE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[WORDS:[^"]+]]"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[WORDS]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[DESTINATION]]"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
module attributes {
  vrc.external_raw_heap_initialization,
  vrc.byte_heap = {bytes = 16 : i64, initial_value = array<i8>, objects = [{base = 0 : i64, bytes = 16 : i64, kind = "global", name = "buffer"}]}
} {
  "udonhl.global"() <{sym_name = "words", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> {vrc.raw_heap_reason = "non_byte_access"} : () -> ()

  func.func @copies(%to: i32, %from: i32, %size: i32) attributes {vrc.export_id = 1 : i32} {
    %base = arith.constant 0 : i32
    %buffer = "udonhl.inttoptr"(%base) : (i32) -> !udonhl.ptr<0>
    %destination = "udonhl.ptr_add"(%buffer, %to) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %source = "udonhl.ptr_add"(%buffer, %from) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    udonhl.byte_heap_copy %destination, %source, %size : !udonhl.ptr<0>, !udonhl.ptr<0>
    %words = udonhl.address_of @words : !udonhl.ptr<0>
    udonhl.byte_heap_copy %words, %source, %size {raw_destination} : !udonhl.ptr<0>, !udonhl.ptr<0>
    udonhl.byte_heap_copy %destination, %words, %size {raw_source} : !udonhl.ptr<0>, !udonhl.ptr<0>
    return
  }
}

// -----

// A zero fill of the Byte heap is one Array.Clear of its bytes at any
// alignment. A nonzero fill stores the first byte with the array's Set and
// doubles it with BlockCopy: 5 bytes at the constant address 3 copy 1 byte
// to 4, 2 to 5 and 1 to 7.

// CHECK-DAG: {initial = "1", name = "[[ONE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "2", name = "[[TWO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "3", name = "[[THREE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "4", name = "[[FOUR:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "5", name = "[[FIVE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "7", name = "[[SEVEN:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK: udonasm.extern "SystemByteArray.__ctor__SystemInt32__SystemByteArray"
// CHECK: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[START:[^"]+]]"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemArray.__Clear__SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.extern "SystemConvert.__ToByte__SystemInt32__SystemByte"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[START]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_byte"
// CHECK-NEXT: udonasm.extern "SystemByteArray.__Set__SystemInt32_SystemByte__SystemVoid"
// CHECK: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[START]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "__vrc_memset_target"
// CHECK-NEXT: udonasm.push "__vrc_memset_chunk"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.extern "SystemConvert.__ToByte__SystemInt32__SystemByte"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_byte"
// CHECK-NEXT: udonasm.extern "SystemByteArray.__Set__SystemInt32_SystemByte__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[FOUR]]"
// CHECK-NEXT: udonasm.push "[[ONE]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[FIVE]]"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[SEVEN]]"
// CHECK-NEXT: udonasm.push "[[ONE]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NOT: SystemBuffer.__SetByte
module attributes {
  vrc.byte_heap = {bytes = 16 : i64, initial_value = array<i8>, objects = [{base = 0 : i64, bytes = 16 : i64, kind = "global", name = "buffer"}]}
} {
  func.func @fills(%at: i32, %value: i8, %size: i32) attributes {vrc.export_id = 1 : i32} {
    %base = arith.constant 0 : i32
    %buffer = "udonhl.inttoptr"(%base) : (i32) -> !udonhl.ptr<0>
    %start = "udonhl.ptr_add"(%buffer, %at) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %zero = arith.constant 0 : i8
    udonhl.byte_heap_fill %start, %zero, %size : !udonhl.ptr<0>
    udonhl.byte_heap_fill %start, %value, %size : !udonhl.ptr<0>
    %three = arith.constant 3 : i32
    %fixed = "udonhl.ptr_add"(%buffer, %three) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %five = arith.constant 5 : i32
    udonhl.byte_heap_fill %fixed, %value, %five : !udonhl.ptr<0>
    return
  }
}

// -----

// Both ends of a Byte heap copy cannot be raw: that is a raw memcpy.
module {
  func.func @raw_both(%pointer: i32, %size: i32) attributes {vrc.export_id = 1 : i32} {
    %address = "udonhl.inttoptr"(%pointer) : (i32) -> !udonhl.ptr<0>
    // expected-error @below {{'udonhl.byte_heap_copy' op cannot have both ends in the raw heap}}
    udonhl.byte_heap_copy %address, %address, %size {raw_destination, raw_source} : !udonhl.ptr<0>, !udonhl.ptr<0>
    return
  }
}
