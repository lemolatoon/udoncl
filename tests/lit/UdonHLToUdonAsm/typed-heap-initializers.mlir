// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s --check-prefix=CREATED

// With an external initializer, the binding sets every typed heap from an
// image of its own (docs/architecture/host-typed-heaps.md, stage 8): the
// little-endian elements of the whole array, zeros included. Each heap's
// slot is public, and the program neither creates it nor needs its length.
// The Single bank holds the placed part (one zero element) and then the
// typed global @table, whose -0.0 keeps its bits 0x80000000. Nothing is
// staged in the raw heap, which this program then does not need at all.

// CHECK-DAG: {initial = "null", name = "__vrc_byte_heap", public, type = "SystemByteArray"}
// CHECK-DAG: {initial = "null", name = "__vrc_global_bank_i32", public, type = "SystemInt32Array"}
// CHECK-DAG: {initial = "null", name = "__vrc_global_bank_f32", public, type = "SystemSingleArray"}
// CHECK-DAG: {initial = "null", name = "__vrc_uint16_heap", public, type = "SystemUInt16Array"}
// CHECK-DAG: udonasm.typed_heap_initializers = [{element_type = "SystemByte", heap = "Byte", image = array<i8: 0, -7, 0, 0>, initializer = "byte-heap.bytes", length = 4 : i64, slot = "__vrc_byte_heap"}, {element_type = "SystemInt32", heap = "Int32", image = array<i8: -2, -1, -1, -1, 0, 0, 0, 0>, initializer = "int32-heap.bytes", length = 2 : i64, slot = "__vrc_global_bank_i32"}, {element_type = "SystemSingle", heap = "Single", image = array<i8: 0, 0, 0, 0, 0, 0, 0, -128, 0, 0, -64, 63>, initializer = "single-heap.bytes", length = 3 : i64, slot = "__vrc_global_bank_f32"}, {element_type = "SystemUInt16", heap = "UInt16", image = array<i8: 1, 0, -2, -1, 0, 0>, initializer = "uint16-heap.bytes", length = 3 : i64, slot = "__vrc_uint16_heap"}]
// CHECK-DAG: raw_heap_bytes = 0 : i64
// CHECK-DAG: typed_heaps = [{element_type = "SystemByte", heap = "Byte", initialized_length = 2 : i64, initializer = "byte-heap.bytes", length = 4 : i64, slot = "__vrc_byte_heap"}, {element_type = "SystemInt32", heap = "Int32", initialized_length = 1 : i64, initializer = "int32-heap.bytes", length = 2 : i64, slot = "__vrc_global_bank_i32"}, {element_type = "SystemSingle", heap = "Single", initialized_length = 0 : i64, initializer = "single-heap.bytes", length = 3 : i64, slot = "__vrc_global_bank_f32"}, {element_type = "SystemUInt16", heap = "UInt16", initialized_length = 2 : i64, initializer = "uint16-heap.bytes", length = 3 : i64, slot = "__vrc_uint16_heap"}]

// CREATED-NOT: __vrc_byte_heap_length
// CREATED-NOT: __vrc_uint16_heap_length
// CREATED-NOT: Array.__ctor__
// CREATED-NOT: heap_image
// CREATED-NOT: __vrc_raw_heap
module attributes {
  vrc.external_raw_heap_initialization,
  vrc.byte_heap = {bytes = 4 : i64, initial_value = array<i8: 0, -7>, objects = [{base = 1 : i64, bytes = 3 : i64, kind = "global", name = "bytes"}]},
  vrc.typed_heaps = {
    int32 = {length = 2 : i64, initial_value = array<i32: -2>},
    single = {length = 1 : i64, initial_value = array<i32>},
    uint16 = {length = 3 : i64, initial_value = array<i16: 1, -2>},
    objects = []
  }
} {
  memref.global "private" @table : memref<2xf32> = dense<[-0.0, 1.5]>

  func.func @read(%index: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %address = "udonhl.inttoptr"(%index) : (i32) -> !udonhl.ptr<0>
    %byte = udonhl.byte_heap_load %address : !udonhl.ptr<0> -> i8
    %wide = arith.extui %byte : i8 to i32
    %word = udonhl.typed_heap_load "Int32"[%index] : i32
    %half = udonhl.typed_heap_load "UInt16"[%index] : i16
    %unsigned = arith.extui %half : i16 to i32
    %placed = udonhl.typed_heap_load "Single"[%index] : f32
    %table = memref.get_global @table : memref<2xf32>
    %position = arith.index_cast %index : i32 to index
    %stored = memref.load %table[%position] : memref<2xf32>
    %sum = arith.addf %placed, %stored : f32
    %bits = arith.fptosi %sum : f32 to i32
    %a = arith.addi %wide, %word : i32
    %b = arith.addi %a, %unsigned : i32
    %c = arith.addi %b, %bits : i32
    return %c : i32
  }
}
