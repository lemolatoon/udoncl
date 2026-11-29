// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// The Byte heap (vrc-place-host-objects) is one SystemByteArray variable of
// the length `vrc.byte_heap.bytes`, separate from the raw heap. An export
// creates it with the other arrays the program allocates itself. Its initial
// image is staged in the raw heap image, after every raw object, and copied
// in with one Buffer.BlockCopy. A byte is one __Get and a ToInt32; a store
// masks the value to 8 bits before the checked ToByte and the __Set, since
// Convert.ToByte halts the VM out of range.

// CHECK-DAG: {initial = "null", name = "__vrc_byte_heap", type = "SystemByteArray"}
// CHECK-DAG: {initial = "8", name = "__vrc_byte_heap_length", type = "SystemInt32"}
// CHECK-DAG: {initial = "null", name = "__vrc_byte_heap_byte", type = "SystemByte"}
// The image is the 3 bytes at raw byte 8, copied to Byte heap index 0, and
// a store masks with 255.
// CHECK-DAG: {initial = "8", name = "[[IMAGE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "0", name = "[[ZERO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "3", name = "[[COUNT:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "255", name = "[[MASK:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// The raw heap holds the raw global @word at bytes 4..7 and the staged image
// at bytes 8..10.
// CHECK-DAG: udonasm.raw_heap_initializer = array<i8: 0, 0, 0, 0, 1, 0, 0, 0, 7, 8, 9>
// CHECK-DAG: {alignment = 4 : i64, base = 8 : i64, bytes = 3 : i64, kind = "byte_heap_image", name = "__vrc_byte_heap_image", reason = "byte_heap_initial_image"}
// CHECK-DAG: {alignment = 4 : i64, base = 4 : i64, bytes = 4 : i64, kind = "global", name = "word", reason = "{{[a-z_]+}}", typed_heap_reason = "non_byte_access"}
// CHECK-DAG: typed_heap_objects = [{bytes = 3 : i64, kind = "global", name = "table", parts = [{base = 0 : i64, heap = "Byte", length = 3 : i64}]}, {bytes = 5 : i64, kind = "alloca", name = "copy:alloca0", parts = [{base = 3 : i64, heap = "Byte", length = 5 : i64}]}]
// CHECK-DAG: typed_heaps = [{element_type = "SystemByte", heap = "Byte", image_base = 8 : i64, initialized_length = 3 : i64, length = 8 : i64, slot = "__vrc_byte_heap"}]
// CHECK: udonasm.push "__vrc_byte_heap_length"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.extern "SystemByteArray.__ctor__SystemInt32__SystemByteArray"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[IMAGE]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "[[COUNT]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_byte"
// CHECK-NEXT: udonasm.extern "SystemByteArray.__Get__SystemInt32__SystemByte"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_byte"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToInt32__SystemByte__SystemInt32"
// CHECK: udonasm.push "[[MASK]]"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_masked"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_masked"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_byte"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToByte__SystemInt32__SystemByte"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap_byte"
// CHECK-NEXT: udonasm.extern "SystemByteArray.__Set__SystemInt32_SystemByte__SystemVoid"
module attributes {
  vrc.external_raw_heap_initialization,
  vrc.byte_heap = {bytes = 8 : i64, initial_value = array<i8: 7, 8, 9>, objects = [{base = 0 : i64, bytes = 3 : i64, kind = "global", name = "table"}, {base = 3 : i64, bytes = 5 : i64, kind = "alloca", name = "copy:alloca0"}]}
} {
  "udonhl.global"() <{sym_name = "word", storage_type = i32, initial_value = 1 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> {vrc.raw_heap_reason = "non_byte_access"} : () -> ()

  func.func @copy(%from: i32, %to: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %table_base = arith.constant 0 : i32
    %table = "udonhl.inttoptr"(%table_base) : (i32) -> !udonhl.ptr<0>
    %source = "udonhl.ptr_add"(%table, %from) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %byte = udonhl.byte_heap_load %source : !udonhl.ptr<0> -> i8
    %buffer_base = arith.constant 3 : i32
    %buffer = "udonhl.inttoptr"(%buffer_base) : (i32) -> !udonhl.ptr<0>
    %target = "udonhl.ptr_add"(%buffer, %to) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %next = arith.addi %byte, %byte : i8
    udonhl.byte_heap_store %next, %target : i8, !udonhl.ptr<0>
    %address = udonhl.address_of @word : !udonhl.ptr<0>
    %word = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %wide = arith.extui %byte : i8 to i32
    %sum = arith.addi %word, %wide : i32
    return %sum : i32
  }
}

// -----

// A Byte heap with no initial image is only created: the raw heap holds
// nothing for it. A raw alloca keeps the name the placement gave it.

// CHECK-NOT: __vrc_byte_heap_image
// CHECK-DAG: {alignment = 1 : i64, base = 4 : i64, bytes = 4 : i64, kind = "alloca", name = "kept:alloca1", reason = "{{[a-z_]+}}", typed_heap_reason = "pointer_compare"}
// CHECK: udonasm.push "__vrc_byte_heap_length"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.extern "SystemByteArray.__ctor__SystemInt32__SystemByteArray"
// CHECK-NOT: SystemBuffer.__BlockCopy
module attributes {
  vrc.byte_heap = {bytes = 4 : i64, initial_value = array<i8>, objects = [{base = 0 : i64, bytes = 4 : i64, kind = "alloca", name = "kept:alloca0"}]}
} {
  func.func @kept(%index: i32) -> i1 attributes {vrc.export_id = 1 : i32} {
    %base = arith.constant 0 : i32
    %local = "udonhl.inttoptr"(%base) : (i32) -> !udonhl.ptr<0>
    %element = "udonhl.ptr_add"(%local, %index) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %byte = udonhl.byte_heap_load %element : !udonhl.ptr<0> -> i8
    udonhl.byte_heap_store %byte, %local : i8, !udonhl.ptr<0>
    %size = arith.constant 4 : i32
    %raw = "udonhl.alloca"(%size) <{alignment = 1 : i64}> {vrc.object_name = "kept:alloca1", vrc.raw_heap_reason = "pointer_compare"} : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%byte, %raw) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    %bits = "udonhl.ptrtoint"(%raw) : (!udonhl.ptr<0>) -> i32
    %zero = arith.constant 0 : i32
    %null = arith.cmpi eq, %bits, %zero : i32
    return %null : i1
  }
}

// -----

// A Byte heap access needs the heap.
module {
  func.func @unplaced(%index: i32) -> i8 attributes {vrc.export_id = 1 : i32} {
    %pointer = "udonhl.inttoptr"(%index) : (i32) -> !udonhl.ptr<0>
    // expected-error @below {{a Byte heap access requires the vrc.byte_heap module attribute}}
    %byte = udonhl.byte_heap_load %pointer : !udonhl.ptr<0> -> i8
    return %byte : i8
  }
}
