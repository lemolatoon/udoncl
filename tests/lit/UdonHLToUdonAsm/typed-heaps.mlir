// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// The Int32 and Single typed heaps (vrc-place-host-objects) are the typed
// global banks of the program, the SystemInt32Array __vrc_global_bank_i32
// and the SystemSingleArray __vrc_global_bank_f32, with the placed parts at
// their first elements. An export creates them with the other arrays the
// program allocates itself. The initial image of each, a prefix of the heap,
// is staged in the raw heap image after every raw object and the Byte heap
// image, and copied in with one Buffer.BlockCopy (int[] to int[] and int[]
// to float[]). An element is one Get or Set of the array, with no bit
// conversion: a float in the Single heap is a float. A copy of elements is
// one Array.Copy, which has memmove semantics within one array, and a clear
// one Array.Clear.

// CHECK-DAG: {initial = "null", name = "__vrc_global_bank_i32", type = "SystemInt32Array"}
// CHECK-DAG: {initial = "null", name = "__vrc_global_bank_f32", type = "SystemSingleArray"}
// CHECK-DAG: {initial = "8", name = "[[INT32_IMAGE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "12", name = "[[INT32_BYTES:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "20", name = "[[SINGLE_IMAGE:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "4", name = "[[SINGLE_BYTES:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-DAG: {initial = "0", name = "[[ZERO:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// The raw heap holds the raw global @word at bytes 4..7, the Int32 image
// (0, 5, 7) at bytes 8..19 and the Single image (1.5) at bytes 20..23.
// CHECK-DAG: udonasm.raw_heap_initializer = array<i8: 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 7, 0, 0, 0, 0, 0, -64, 63>
// CHECK-DAG: {alignment = 4 : i64, base = 8 : i64, bytes = 12 : i64, kind = "typed_heap_image", name = "__vrc_int32_heap_image", reason = "typed_heap_initial_image"}
// CHECK-DAG: {alignment = 4 : i64, base = 20 : i64, bytes = 4 : i64, kind = "typed_heap_image", name = "__vrc_single_heap_image", reason = "typed_heap_initial_image"}
// CHECK-DAG: typed_heap_objects = [{bytes = 24 : i64, kind = "global", logical_base = 8 : i64, name = "pairs", parts = [{base = 0 : i64, fields = [0], heap = "Int32", length = 3 : i64}, {base = 0 : i64, fields = [4], heap = "Single", length = 3 : i64}], stride = 8 : i64}]
// CHECK-DAG: typed_heaps = [{element_type = "SystemInt32", heap = "Int32", image_base = 8 : i64, initialized_length = 3 : i64, length = 6 : i64, slot = "__vrc_global_bank_i32"}, {element_type = "SystemSingle", heap = "Single", image_base = 20 : i64, initialized_length = 1 : i64, length = 3 : i64, slot = "__vrc_global_bank_f32"}]
// CHECK: udonasm.push "__vrc_global_bank_i32"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__ctor__SystemInt32__SystemInt32Array"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[INT32_IMAGE]]"
// CHECK-NEXT: udonasm.push "__vrc_global_bank_i32"
// CHECK-NEXT: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "[[INT32_BYTES]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.push "__vrc_global_bank_f32"
// CHECK-NEXT: udonasm.extern "SystemSingleArray.__ctor__SystemInt32__SystemSingleArray"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[SINGLE_IMAGE]]"
// CHECK-NEXT: udonasm.push "__vrc_global_bank_f32"
// CHECK-NEXT: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "[[SINGLE_BYTES]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.push "__vrc_global_bank_f32"
// CHECK-NEXT: udonasm.push "__0_arg0__param"
// CHECK-NEXT: udonasm.push "[[FLOAT:[^"]+]]"
// CHECK-NEXT: udonasm.extern "SystemSingleArray.__Get__SystemInt32__SystemSingle"
// CHECK: udonasm.push "__vrc_global_bank_i32"
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.extern "SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.push "__vrc_global_bank_f32"
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "[[FLOAT]]"
// CHECK-NEXT: udonasm.extern "SystemSingleArray.__Set__SystemInt32_SystemSingle__SystemVoid"
// CHECK: udonasm.push "__vrc_global_bank_i32"
// CHECK-NEXT: udonasm.push "__0_arg1__param"
// CHECK-NEXT: udonasm.push "__vrc_global_bank_i32"
// CHECK-NEXT: udonasm.push "__0_arg0__param"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemArray.__Copy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK: udonasm.push "__vrc_global_bank_f32"
// CHECK-NEXT: udonasm.push "__0_arg0__param"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemArray.__Clear__SystemArray_SystemInt32_SystemInt32__SystemVoid"
module attributes {
  vrc.external_raw_heap_initialization,
  vrc.typed_heaps = {
    int32 = {length = 6 : i64, initial_value = array<i32: 0, 5, 7>},
    single = {length = 3 : i64, initial_value = array<i32: 1069547520>},
    objects = [{name = "pairs", kind = "global", bytes = 24 : i64, logical_base = 8 : i64, stride = 8 : i64,
                parts = [{heap = "Int32", base = 0 : i64, length = 3 : i64, fields = [0]},
                         {heap = "Single", base = 0 : i64, length = 3 : i64, fields = [4]}]}]
  }
} {
  "udonhl.global"() <{sym_name = "word", storage_type = i32, initial_value = 1 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> {vrc.raw_heap_reason = "int64_field"} : () -> ()

  func.func @move(%from: i32, %to: i32, %count: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %value = udonhl.typed_heap_load "Single"[%from] : f32
    %bits = arith.fptosi %value : f32 to i32
    udonhl.typed_heap_store %bits, "Int32"[%to] : i32
    udonhl.typed_heap_store %value, "Single"[%to] : f32
    udonhl.typed_heap_copy "Int32"[%from], [%to], %count
    udonhl.typed_heap_clear "Single"[%from], %count
    %address = udonhl.address_of @word : !udonhl.ptr<0>
    %word = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    return %word : i32
  }
}

// -----

// The typed globals RaiseLLVMMemory keeps in the banks follow the placed
// parts: @table is element 2 of the Single heap, and its loads add that
// base. A heap without initialized parts has no image to copy.

// CHECK-DAG: typed_global_arrays = [{element_type = "SystemSingle", length = 6 : i64, name = "__vrc_global_bank_f32"}]
// CHECK-DAG: typed_heaps = [{element_type = "SystemSingle", heap = "Single", image_base = 0 : i64, initialized_length = 0 : i64, length = 6 : i64, slot = "__vrc_global_bank_f32"}]
// CHECK-NOT: SystemBuffer.__BlockCopy
// CHECK: udonasm.extern "SystemSingleArray.__ctor__SystemInt32__SystemSingleArray"
// CHECK: udonasm.push "__vrc_typed_bank_base"
// CHECK: udonasm.extern "SystemSingleArray.__Get__SystemInt32__SystemSingle"
// CHECK: udonasm.extern "SystemSingleArray.__Get__SystemInt32__SystemSingle"
module attributes {
  vrc.typed_heaps = {single = {length = 2 : i64, initial_value = array<i32>}, objects = []}
} {
  memref.global "private" @table : memref<4xf32> = dense<[1.0, 2.0, 3.0, 4.0]>

  func.func @both(%index: i32) -> f32 attributes {vrc.export_id = 1 : i32} {
    %table = memref.get_global @table : memref<4xf32>
    %position = arith.index_cast %index : i32 to index
    %stored = memref.load %table[%position] : memref<4xf32>
    %placed = udonhl.typed_heap_load "Single"[%index] : f32
    %sum = arith.addf %stored, %placed : f32
    return %sum : f32
  }
}

// -----

// A typed heap access needs the heap.
module {
  func.func @unplaced(%index: i32) -> f32 attributes {vrc.export_id = 1 : i32} {
    // expected-error @below {{a typed heap access requires the Single heap of the vrc.typed_heaps module attribute}}
    %value = udonhl.typed_heap_load "Single"[%index] : f32
    return %value : f32
  }
}

// -----

module {
  func.func @mistyped(%index: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    // expected-error @below {{the Single heap holds f32 elements}}
    %value = udonhl.typed_heap_load "Single"[%index] : i32
    return %value : i32
  }
}

// -----

module {
  func.func @unknown(%index: i32) attributes {vrc.export_id = 1 : i32} {
    // expected-error @below {{heap must be "Int32", "Single" or "UInt16"}}
    udonhl.typed_heap_clear "Byte"[%index], %index
    return
  }
}
