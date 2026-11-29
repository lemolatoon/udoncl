// RUN: %vrc-opt --split-input-file --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// A zero memset of the raw heap whose address and size are known word
// multiples is one Array.Clear of literal words: Array.Clear counts elements
// of the SystemInt32Array. The global sits at raw byte 4, so bytes 8..15 are
// words 2 and 3.

// CHECK-DAG: {initial = "2", name = "[[TWO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-NOT: __vrc_raw_memset_scratch_counter
// CHECK: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.extern "SystemArray.__Clear__SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NOT: SystemBuffer
// CHECK-NOT: SystemInt32Array.__Set
// CHECK: udonasm.jump
module attributes {vrc.external_raw_heap_initialization} {
  "udonhl.global"() <{sym_name = "words", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @clear() attributes {vrc.export_id = 1 : i32} {
    %words = udonhl.address_of @words : !udonhl.ptr<0>
    %four = arith.constant 4 : i32
    %second = "udonhl.ptr_add"(%words, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %zero = arith.constant 0 : i8
    %eight = arith.constant 8 : i32
    "udonhl.memset"(%second, %zero, %eight) : (!udonhl.ptr<0>, i8, i32) -> ()
    return
  }
}

// -----

// A memset of zero bytes stores nothing.

// CHECK-NOT: SystemArray.__Clear
// CHECK-NOT: SystemBuffer
// CHECK-NOT: SystemInt32Array.__Set
// CHECK: udonasm.jump
module attributes {vrc.external_raw_heap_initialization} {
  "udonhl.global"() <{sym_name = "words", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @nothing() attributes {vrc.export_id = 1 : i32} {
    %words = udonhl.address_of @words : !udonhl.ptr<0>
    %zero = arith.constant 0 : i8
    %none = arith.constant 0 : i32
    "udonhl.memset"(%words, %zero, %none) : (!udonhl.ptr<0>, i8, i32) -> ()
    return
  }
}

// -----

// A nonzero memset of a constant size stores its first byte with
// Buffer.SetByte (the value masked to 8 bits before the checked
// Convert.ToByte) and doubles the filled prefix with literal BlockCopy
// counts: 7 bytes at raw byte 5 are 1 + 1 + 2 + 3 bytes.

// CHECK-DAG: {initial = "1", name = "[[ONE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "2", name = "[[TWO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "3", name = "[[THREE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "5", name = "[[FIVE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "6", name = "[[SIX:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "7", name = "[[SEVEN:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "9", name = "[[NINE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "255", name = "[[MASK:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-NOT: __vrc_raw_memset_scratch_counter
// CHECK: udonasm.push "[[MASK]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_masked"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_memset_masked"
// CHECK-NEXT: udonasm.push "__vrc_memset_byte"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToByte__SystemInt32__SystemByte"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[FIVE]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_byte"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__SetByte__SystemArray_SystemInt32_SystemByte__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[FIVE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[SIX]]"
// CHECK-NEXT: udonasm.push "[[ONE]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[FIVE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[SEVEN]]"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[FIVE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[NINE]]"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NOT: SystemArray.__Clear
module attributes {vrc.external_raw_heap_initialization} {
  "udonhl.global"() <{sym_name = "words", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @fill() attributes {vrc.export_id = 1 : i32} {
    %words = udonhl.address_of @words : !udonhl.ptr<0>
    %one = arith.constant 1 : i32
    %second = "udonhl.ptr_add"(%words, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %value = arith.constant -86 : i8
    %seven = arith.constant 7 : i32
    "udonhl.memset"(%second, %value, %seven) : (!udonhl.ptr<0>, i8, i32) -> ()
    return
  }
}

// -----

// A zero memset whose address or size is not known clears words when a
// run-time test finds both word aligned, and otherwise fills bytes: the first
// with SetByte, then a loop that copies min(filled, size - filled) bytes of
// the filled prefix after itself, for a size that is positive.

// CHECK-DAG: {initial = "0", name = "[[ZERO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "1", name = "[[ONE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "2", name = "[[TWO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "3", name = "[[THREE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-NOT: __vrc_raw_memset_scratch_counter
// CHECK: udonasm.extern "SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "[[ADDRESS:[^"]+]]"
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "__vrc_memset_alignment"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_memset_alignment"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_alignment"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_memset_alignment"
// CHECK-NEXT: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_aligned"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean"
// CHECK-NEXT: udonasm.push "__vrc_memset_aligned"
// CHECK-NEXT: udonasm.jump_if_false [[UNALIGNED:[0-9]+]]
// CHECK-NEXT: udonasm.push "[[ADDRESS]]"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_word_index"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_word_count"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "__vrc_memset_word_index"
// CHECK-NEXT: udonasm.push "__vrc_memset_word_count"
// CHECK-NEXT: udonasm.extern "SystemArray.__Clear__SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NEXT: udonasm.jump [[DONE:[0-9]+]]
// CHECK-NEXT: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "__vrc_memset_condition"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean"
// CHECK-NEXT: udonasm.push "__vrc_memset_condition"
// CHECK-NEXT: udonasm.jump_if_false [[DONE]]
// CHECK: udonasm.extern "SystemBuffer.__SetByte__SystemArray_SystemInt32_SystemByte__SystemVoid"
// CHECK-NEXT: udonasm.push "[[ONE]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_filled"
// CHECK-NEXT: udonasm.copy
// CHECK-NEXT: udonasm.push "__vrc_memset_filled"
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "__vrc_memset_condition"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean"
// CHECK-NEXT: udonasm.push "__vrc_memset_condition"
// CHECK-NEXT: udonasm.jump_if_false [[DONE]]
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "__vrc_memset_filled"
// CHECK-NEXT: udonasm.push "__vrc_memset_chunk"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_memset_filled"
// CHECK-NEXT: udonasm.push "__vrc_memset_chunk"
// CHECK-NEXT: udonasm.push "__vrc_memset_condition"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean"
// CHECK-NEXT: udonasm.push "__vrc_memset_condition"
// CHECK-NEXT: udonasm.jump_if_false
// CHECK-NEXT: udonasm.push "__vrc_memset_filled"
// CHECK-NEXT: udonasm.push "__vrc_memset_chunk"
// CHECK-NEXT: udonasm.copy
// CHECK-NEXT: udonasm.push "[[ADDRESS]]"
// CHECK-NEXT: udonasm.push "__vrc_memset_filled"
// CHECK-NEXT: udonasm.push "__vrc_memset_target"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[ADDRESS]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "__vrc_memset_target"
// CHECK-NEXT: udonasm.push "__vrc_memset_chunk"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_memset_filled"
// CHECK-NEXT: udonasm.push "__vrc_memset_chunk"
// CHECK-NEXT: udonasm.push "__vrc_memset_filled"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.jump
module attributes {vrc.external_raw_heap_initialization} {
  "udonhl.global"() <{sym_name = "words", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @dynamic(%offset: i32, %size: i32) attributes {vrc.export_id = 1 : i32} {
    %words = udonhl.address_of @words : !udonhl.ptr<0>
    %start = "udonhl.ptr_add"(%words, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %zero = arith.constant 0 : i8
    "udonhl.memset"(%start, %zero, %size) : (!udonhl.ptr<0>, i8, i32) -> ()
    return
  }
}

// -----

// A zero memset known not to be word aligned needs no run-time test: it is
// the byte fill.

// CHECK-NOT: __vrc_memset_aligned
// CHECK-NOT: SystemArray.__Clear
// CHECK: udonasm.extern "SystemBuffer.__SetByte__SystemArray_SystemInt32_SystemByte__SystemVoid"
// CHECK-NOT: SystemArray.__Clear
module attributes {vrc.external_raw_heap_initialization} {
  "udonhl.global"() <{sym_name = "words", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @unaligned(%offset: i32) attributes {vrc.export_id = 1 : i32} {
    %words = udonhl.address_of @words : !udonhl.ptr<0>
    %start = "udonhl.ptr_add"(%words, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %zero = arith.constant 0 : i8
    %six = arith.constant 6 : i32
    "udonhl.memset"(%start, %zero, %six) : (!udonhl.ptr<0>, i8, i32) -> ()
    return
  }
}
