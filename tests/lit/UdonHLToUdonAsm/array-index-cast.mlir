// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl,vrc-lower-udonhl-to-udonasm) --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=arith.index_cast' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t

// CHECK-DAG: SystemInt32Array.__Get__SystemInt32__SystemInt32
// CHECK1-COUNT-2: udonasm.copy

module {
  memref.global "private" @values : memref<4xi32> = dense<[4, 5, 6, 7]>
  func.func @indexed(%position: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %values = memref.get_global @values : memref<4xi32>
    %index = arith.index_cast %position : i32 to index
    %value = memref.load %values[%index] : memref<4xi32>
    %roundtrip = arith.index_cast %index : index to i32
    %result = arith.addi %value, %roundtrip : i32
    return %result : i32
  }
}
