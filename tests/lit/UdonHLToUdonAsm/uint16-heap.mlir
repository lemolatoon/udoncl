// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// The UInt16 heap (vrc-place-host-objects) is the SystemUInt16Array
// __vrc_uint16_heap of the length `vrc.typed_heaps.uint16.length`, created by
// an export with the other arrays the program allocates itself. Its initial
// image, the 16 bits of its first elements, is staged in the raw heap image
// after the other heaps' images and copied in with one Buffer.BlockCopy
// (int[] to ushort[], 2 bytes per element). An element is one Get and a
// ToInt32(UInt16): the i16 value is zero-extended in its SystemInt32 slot,
// like a raw i16 load. A store masks the value to 16 bits before the checked
// ToUInt16(Int32), which halts the VM out of range, and the Set. A copy of
// elements is one Array.Copy and a clear one Array.Clear.

// CHECK-DAG: {initial = "null", name = "__vrc_uint16_heap", type = "SystemUInt16Array"}
// CHECK-DAG: {initial = "6", name = "__vrc_uint16_heap_length", type = "SystemInt32"}
// CHECK-DAG: {initial = "null", name = "__vrc_uint16_heap_value", type = "SystemUInt16"}
// CHECK-DAG: {initial = "8", name = "[[IMAGE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "6", name = "[[BYTES:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "0", name = "[[ZERO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "65535", name = "[[MASK:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// The raw heap holds the raw global @word at bytes 4..7 and the UInt16 image
// (1, -2 as 0xFFFE, 3) at bytes 8..13.
// CHECK-DAG: udonasm.raw_heap_initializer = array<i8: 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, -2, -1, 3, 0>
// CHECK-DAG: {alignment = 4 : i64, base = 8 : i64, bytes = 6 : i64, kind = "typed_heap_image", name = "__vrc_uint16_heap_image", reason = "typed_heap_initial_image"}
// CHECK-DAG: typed_heap_objects = [{bytes = 12 : i64, kind = "global", logical_base = 2 : i64, name = "halves", parts = [{base = 0 : i64, fields = [0], heap = "UInt16", length = 6 : i64}], stride = 2 : i64}]
// CHECK-DAG: typed_heaps = [{element_type = "SystemUInt16", heap = "UInt16", image_base = 8 : i64, initialized_length = 3 : i64, length = 6 : i64, slot = "__vrc_uint16_heap"}]
// CHECK: udonasm.push "__vrc_uint16_heap_length"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap"
// CHECK-NEXT: udonasm.extern "SystemUInt16Array.__ctor__SystemInt32__SystemUInt16Array"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[IMAGE]]"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap"
// CHECK-NEXT: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "[[BYTES]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.push "__vrc_uint16_heap"
// CHECK-NEXT: udonasm.push "__0_arg0__param"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap_value"
// CHECK-NEXT: udonasm.extern "SystemUInt16Array.__Get__SystemInt32__SystemUInt16"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap_value"
// CHECK-NEXT: udonasm.push "[[VALUE:[^"]+]]"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToInt32__SystemUInt16__SystemInt32"
// CHECK: udonasm.push "[[MASK]]"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap_masked"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap_masked"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap_value"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToUInt16__SystemInt32__SystemUInt16"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap"
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap_value"
// CHECK-NEXT: udonasm.extern "SystemUInt16Array.__Set__SystemInt32_SystemUInt16__SystemVoid"
// CHECK: udonasm.push "__vrc_uint16_heap"
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap"
// CHECK-NEXT: udonasm.push "__0_arg0__param"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemArray.__Copy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.push "__vrc_uint16_heap"
// CHECK-NEXT: udonasm.push "__0_arg0__param"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemArray.__Clear__SystemArray_SystemInt32_SystemInt32__SystemVoid"
module attributes {
  vrc.external_raw_heap_initialization,
  vrc.typed_heaps = {
    uint16 = {length = 6 : i64, initial_value = array<i16: 1, -2, 3>},
    objects = [{name = "halves", kind = "global", bytes = 12 : i64, logical_base = 2 : i64, stride = 2 : i64,
                parts = [{heap = "UInt16", base = 0 : i64, length = 6 : i64, fields = [0]}]}]
  }
} {
  "udonhl.global"() <{sym_name = "word", storage_type = i32, initial_value = 1 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> {vrc.raw_heap_reason = "int64_field"} : () -> ()

  func.func @move(%from: i32, %to: i32, %count: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %value = udonhl.typed_heap_load "UInt16"[%from] : i16
    %wide = arith.extui %value : i16 to i32
    udonhl.typed_heap_store %value, "UInt16"[%to] : i16
    udonhl.typed_heap_copy "UInt16"[%from], [%to], %count
    udonhl.typed_heap_clear "UInt16"[%from], %count
    %address = udonhl.address_of @word : !udonhl.ptr<0>
    %word = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %sum = arith.addi %word, %wide : i32
    return %sum : i32
  }
}

// -----

// An i1 of the Byte heap is a byte of 0 or 1, as in the raw heap: a load is
// the byte compared with 0, a store the byte 1 for true and 0 for false.

// CHECK-DAG: {initial = "0", name = "[[ZERO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "1", name = "[[ONE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK: udonasm.extern "SystemByteArray.__Get__SystemInt32__SystemByte"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_byte"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_masked"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToInt32__SystemByte__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_masked"
// CHECK-NEXT: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "[[FLAG:[^"]+]]"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_Inequality__SystemInt32_SystemInt32__SystemBoolean"
// CHECK: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_masked"
// CHECK-NEXT: udonasm.copy
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.jump_if_false
// CHECK-NEXT: udonasm.push "[[ONE]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_masked"
// CHECK-NEXT: udonasm.copy
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_masked"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_byte"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToByte__SystemInt32__SystemByte"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_byte"
// CHECK-NEXT: udonasm.extern "SystemByteArray.__Set__SystemInt32_SystemByte__SystemVoid"
module attributes {
  vrc.byte_heap = {bytes = 2 : i64, initial_value = array<i8: 0, 1>, objects = [{base = 1 : i64, bytes = 1 : i64, kind = "global", name = "ready"}]}
} {
  func.func @toggle() -> i1 attributes {vrc.export_id = 1 : i32} {
    %true = arith.constant true
    %base = arith.constant 1 : i32
    %ready = "udonhl.inttoptr"(%base) : (i32) -> !udonhl.ptr<0>
    %old = udonhl.byte_heap_load %ready : !udonhl.ptr<0> -> i1
    %new = arith.xori %old, %true : i1
    udonhl.byte_heap_store %new, %ready : i1, !udonhl.ptr<0>
    return %old : i1
  }
}

// -----

module {
  func.func @mistyped(%index: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    // expected-error @below {{the UInt16 heap holds i16 elements}}
    %value = udonhl.typed_heap_load "UInt16"[%index] : i32
    return %value : i32
  }
}

// -----

// A UInt16 heap access needs the heap.
module {
  func.func @unplaced(%index: i32) -> i16 attributes {vrc.export_id = 1 : i32} {
    // expected-error @below {{a typed heap access requires the UInt16 heap of the vrc.typed_heaps module attribute}}
    %value = udonhl.typed_heap_load "UInt16"[%index] : i16
    return %value : i16
  }
}
