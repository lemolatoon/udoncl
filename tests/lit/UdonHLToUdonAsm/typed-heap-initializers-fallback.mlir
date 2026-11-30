// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s --check-prefix=UNSTAGED

// Without an external initializer (docs/architecture/host-typed-heaps.md,
// stage 8), an export creates every typed heap and writes each initial
// element that is not all zero bits into it with code: a byte through the
// checked Convert.ToByte, a UInt16 element through Convert.ToUInt16, a float
// from its bits. Nothing is staged in the raw heap, which this program then
// does not need, and nothing is copied.

// CHECK-DAG: {initial = "null", name = "__vrc_byte_heap", type = "SystemByteArray"}
// CHECK-DAG: {initial = "4", name = "__vrc_byte_heap_length", type = "SystemInt32"}
// CHECK-DAG: {initial = "null", name = "__vrc_uint16_heap", type = "SystemUInt16Array"}
// CHECK-DAG: raw_heap_bytes = 0 : i64
// CHECK-DAG: typed_heaps = [{element_type = "SystemByte", heap = "Byte", initialized_length = 2 : i64, length = 4 : i64, slot = "__vrc_byte_heap"}, {element_type = "SystemInt32", heap = "Int32", initialized_length = 1 : i64, length = 2 : i64, slot = "__vrc_global_bank_i32"}, {element_type = "SystemSingle", heap = "Single", initialized_length = 0 : i64, length = 3 : i64, slot = "__vrc_global_bank_f32"}, {element_type = "SystemUInt16", heap = "UInt16", initialized_length = 2 : i64, length = 3 : i64, slot = "__vrc_uint16_heap"}]
// The Byte heap: only element 1 (-7, the byte 249) is not zero.
// CHECK: udonasm.extern "SystemByteArray.__ctor__SystemInt32__SystemByteArray"
// CHECK: udonasm.push "__vrc_typed_heap_init_byte"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToByte__SystemInt32__SystemByte"
// CHECK-NEXT: udonasm.push "__vrc_byte_heap"
// CHECK-NEXT: udonasm.push "__vrc_global_init_index"
// CHECK-NEXT: udonasm.push "__vrc_typed_heap_init_byte"
// CHECK-NEXT: udonasm.extern "SystemByteArray.__Set__SystemInt32_SystemByte__SystemVoid"
// The UInt16 heap: 1 and 0xFFFE.
// CHECK: udonasm.extern "SystemUInt16Array.__ctor__SystemInt32__SystemUInt16Array"
// CHECK: udonasm.push "__vrc_typed_heap_init_uint16"
// CHECK-NEXT: udonasm.extern "SystemConvert.__ToUInt16__SystemInt32__SystemUInt16"
// CHECK-NEXT: udonasm.push "__vrc_uint16_heap"
// CHECK-NEXT: udonasm.push "__vrc_global_init_index"
// CHECK-NEXT: udonasm.push "__vrc_typed_heap_init_uint16"
// CHECK-NEXT: udonasm.extern "SystemUInt16Array.__Set__SystemInt32_SystemUInt16__SystemVoid"
// CHECK: udonasm.extern "SystemUInt16Array.__Set__SystemInt32_SystemUInt16__SystemVoid"
// The Int32 heap: the placed -2.
// CHECK: udonasm.extern "SystemInt32Array.__ctor__SystemInt32__SystemInt32Array"
// CHECK: udonasm.extern "SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid"
// The Single heap: the typed global's -0.0 and 1.5.
// CHECK: udonasm.extern "SystemSingleArray.__ctor__SystemInt32__SystemSingleArray"
// CHECK-COUNT-2: udonasm.extern "SystemSingleArray.__Set__SystemInt32_SystemSingle__SystemVoid"
// CHECK-NOT: __Set__
// CHECK: udonasm.extern "SystemByteArray.__Get__SystemInt32__SystemByte"

// UNSTAGED-NOT: heap_image
// UNSTAGED-NOT: image_base
// UNSTAGED-NOT: __vrc_raw_heap
// UNSTAGED-NOT: typed_heap_initializers
// UNSTAGED-NOT: SystemBuffer.__BlockCopy
module attributes {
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
