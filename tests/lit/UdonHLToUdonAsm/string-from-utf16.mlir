// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// udonhl.string_from_utf16 copies `count` UTF-16 code units from the raw
// heap into a new SystemCharArray and constructs a System.String from it.
// Each code unit is a little-endian i16 raw load (two packed bytes), widened
// to SystemChar by SystemConvert.ToChar, which accepts 0..65535.

// The raw heap exists although no global or alloca is planned: the units
// are read from it.
// CHECK-DAG: name = "__vrc_raw_heap", type = "SystemInt32Array"
// CHECK-DAG: {initial = "null", name = "__vrc_string_from_utf16_chars", type = "SystemCharArray"}
// CHECK-DAG: {initial = "null", name = "__vrc_string_from_utf16_char", type = "SystemChar"}
// CHECK-DAG: {initial = "0", name = "[[ZERO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "1", name = "[[ONE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "2", name = "[[TWO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "3", name = "[[THREE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "8", name = "[[EIGHT:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "255", name = "[[BYTE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}

// CHECK: udonasm.extern "SystemInt32Array.__ctor__SystemInt32__SystemInt32Array"
// CHECK: udonasm.push "[[COUNT:__[0-9]+_arg1__param]]"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_chars"
// CHECK-NEXT: udonasm.extern "SystemCharArray.__ctor__SystemInt32__SystemCharArray"
// CHECK-NEXT: udonasm.push "[[UNITS:__[0-9]+_arg0__param]]"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_address"
// CHECK-NEXT: udonasm.copy
// CHECK-NEXT: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_index"
// CHECK-NEXT: udonasm.copy
// The loop head (byte address 164) compares the index with the count.
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_index"
// CHECK-NEXT: udonasm.push "[[COUNT]]"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_condition"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_condition"
// CHECK-NEXT: udonasm.jump_if_false 880
// The low byte of the code unit: the word of the address, shifted by the
// byte offset within the word.
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_address"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_word_index"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_address"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_offset"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_offset"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_shift"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_word_index"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_word"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__Get__SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_word"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_shift"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_shifted"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_shifted"
// CHECK-NEXT: udonasm.push "[[BYTE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_byte"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_byte"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_bits"
// CHECK-NEXT: udonasm.copy
// The high byte, at the next byte address, is shifted by 8 and combined.
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_address"
// CHECK-NEXT: udonasm.push "[[ONE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_index"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_index"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_word_index"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_index"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_offset"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_offset"
// CHECK-NEXT: udonasm.push "[[THREE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_shift"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_word_index"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_word"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__Get__SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_word"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_shift"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_shifted"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_byte_load_shifted"
// CHECK-NEXT: udonasm.push "[[BYTE]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_byte"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_byte"
// CHECK-NEXT: udonasm.push "[[EIGHT]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_component"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_bits"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_component"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_combined"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_combined"
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_bits"
// CHECK-NEXT: udonasm.copy
// CHECK-NEXT: udonasm.push "__vrc_raw_load_i32_scratch_bits"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_unit"
// CHECK-NEXT: udonasm.copy
// The code unit becomes the char at the index.
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_unit"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_char"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToChar__SystemInt32__SystemChar"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_chars"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_index"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_char"
// CHECK-NEXT: udonasm.extern "SystemCharArray.__Set__SystemInt32_SystemChar__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_index"
// CHECK-NEXT: udonasm.push "[[ONE]]"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_index"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_address"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_address"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.jump 164
// After the loop (byte address 880) the whole array becomes the string.
// CHECK-NEXT: udonasm.push "__vrc_string_from_utf16_chars"
// CHECK-NEXT: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "[[COUNT]]"
// CHECK-NEXT: udonasm.push "[[TEXT:[^"]+]]"
// CHECK-NEXT: udonasm.extern "SystemString.__ctor__SystemCharArray_SystemInt32_SystemInt32__SystemString"
// CHECK-NEXT: udonasm.push "[[TEXT]]"
// CHECK-NEXT: udonasm.extern "UnityEngineDebug.__Log__SystemObject__SystemVoid"
func.func @log(%units: !udonhl.ptr<0>, %count: i32) attributes {vrc.export_id = 1 : i32} {
  %text = udonhl.string_from_utf16 %units, %count : !udonhl.ptr<0> -> !udonhl.ptr<200>
  udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%text) : (!udonhl.ptr<200>) -> ()
  return
}
