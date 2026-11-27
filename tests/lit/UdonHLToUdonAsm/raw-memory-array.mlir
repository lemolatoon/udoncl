// RUN: %vrc-opt --split-input-file --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// udonhl.raw_memory_array is the raw heap itself: the one SystemInt32Array
// variable every raw load and store indexes. An extern is handed that
// variable, not a copy. udonhl.raw_word_index is the word of the raw heap
// that holds the byte address: the address shifted right by two.

// The global is the words 1 to 4 of the raw heap; one int32 is one word.
"udonhl.global"() <{sym_name = "values", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 3, 0, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

// CHECK-DAG: {initial = "null", name = "__vrc_raw_heap", type = "SystemInt32Array"}
// CHECK-DAG: {initial = "2", name = "[[TWO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "4", name = "[[ADDRESS:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "1", name = "[[START:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: raw_objects = [{alignment = 4 : i64, base = 4 : i64, bytes = 16 : i64, kind = "global", name = "values"

// The sorted range starts at the word of @values: its byte address 4,
// shifted by two. (The first use of __vrc_globals_one tests whether the
// globals are initialized, the second marks them so.)
// CHECK: udonasm.push "__vrc_globals_one"
// CHECK: udonasm.push "__vrc_globals_one"
// CHECK-NEXT: udonasm.push "__vrc_globals_initialized"
// CHECK-NEXT: udonasm.copy
// CHECK-NEXT: udonasm.push "[[ADDRESS]]"
// CHECK-NEXT: udonasm.push "[[BASE:[^"]+]]"
// CHECK-NEXT: udonasm.copy
// CHECK-NEXT: udonasm.push "[[BASE]]"
// CHECK-NEXT: udonasm.push "[[TWO]]"
// CHECK-NEXT: udonasm.push "[[INDEX:[^"]+]]"
// CHECK-NEXT: udonasm.extern "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[INDEX]]"
// CHECK-NEXT: udonasm.push "[[COUNT:[^"]+]]"
// CHECK-NEXT: udonasm.extern "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"
// The sorted words are read back through the same variable.
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[START]]"
// CHECK-NEXT: udonasm.push "[[FIRST:[^"]+]]"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__Get__SystemInt32__SystemInt32"
// The length of the array is the length of the raw heap.
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[LENGTH:[^"]+]]"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__get_Length__SystemInt32"
func.func @sort(%count: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
  %values = udonhl.address_of @values : !udonhl.ptr<0>
  %heap = udonhl.raw_memory_array : !udonhl.ptr<201>
  %index = udonhl.raw_word_index %values : !udonhl.ptr<0>
  udonhl.extern_call "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"(%heap, %index, %count) : (!udonhl.ptr<201>, i32, i32) -> ()
  %first = "udonhl.load"(%values) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  %length = "udonhl.i32_array_length"(%heap) : (!udonhl.ptr<201>) -> i32
  %sum = arith.addi %first, %length : i32
  return %sum : i32
}

// -----

// Without any raw global or alloca the raw heap is still created for the
// array to be handed out.
// CHECK-DAG: {initial = "null", name = "__vrc_raw_heap", type = "SystemInt32Array"}
// CHECK-DAG: {initial = "2", name = "__vrc_raw_heap_length", type = "SystemInt32"}
// CHECK: udonasm.push "__vrc_raw_heap_length"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__ctor__SystemInt32__SystemInt32Array"
// CHECK: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__get_Length__SystemInt32"
func.func @heap_length() -> i32 attributes {vrc.export_id = 1 : i32} {
  %heap = udonhl.raw_memory_array : !udonhl.ptr<201>
  %length = "udonhl.i32_array_length"(%heap) : (!udonhl.ptr<201>) -> i32
  return %length : i32
}
