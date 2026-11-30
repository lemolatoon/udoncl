// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// Without an external initializer, an export creates the typed global bank
// and writes every initial element that is not all zero bits into it. A
// -0.0 is not: its bits are 0x80000000, and the new array holds +0.0, so it
// is written like 1.5. Only the +0.0 is left to the array's zeros.

// CHECK: udonasm.extern "SystemSingleArray.__ctor__SystemInt32__SystemSingleArray"
// CHECK-COUNT-2: udonasm.extern "SystemSingleArray.__Set__SystemInt32_SystemSingle__SystemVoid"
// CHECK-NOT: udonasm.extern "SystemSingleArray.__Set__SystemInt32_SystemSingle__SystemVoid"
// CHECK: udonasm.extern "SystemSingleArray.__Get__SystemInt32__SystemSingle"
module {
  memref.global "private" @table : memref<3xf32> = dense<[-0.0, 1.5, 0.0]>

  func.func @read(%index: i32) -> f32 attributes {vrc.export_id = 1 : i32} {
    %table = memref.get_global @table : memref<3xf32>
    %position = arith.index_cast %index : i32 to index
    %value = memref.load %table[%position] : memref<3xf32>
    return %value : f32
  }
}
