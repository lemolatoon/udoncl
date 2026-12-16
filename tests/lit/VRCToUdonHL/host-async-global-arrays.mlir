// RUN: %vrc-opt --vrc-lower-host-to-async --async-func-to-async-runtime --vrc-prepare-udon-async-runtime --vrc-allocate-host-storage --vrc-analyze-host-storage %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t
// RUN: %FileCheck %s --check-prefix=SPILL < %t

// CHECK-DAG: memref.load
// CHECK-DAG: memref.store
// CHECK-DAG: udonhl.spill_store
// CHECK1-COUNT-2: memref.get_global
// CHECK1-NOT: memref.get_global
// SPILL-NOT: udonhl.spill_{{.*}}memref<

module {
  memref.global "private" @prompt : memref<64xi32>
  memref.global "private" @generated : memref<32xi32>
  func.func @global_arrays(%event: !vrc.event) -> i32 attributes {
    vrc.async_effect = "may_suspend"
  } {
    %index = arith.constant 0 : index
    %prompt = memref.get_global @prompt : memref<64xi32>
    %generated = memref.get_global @generated : memref<32xi32>
    %value = memref.load %prompt[%index] : memref<64xi32>
    %first = vrc.await %event : (!vrc.event) -> i32
    memref.store %value, %generated[%index] : memref<32xi32>
    %second = vrc.await %event : (!vrc.event) -> i32
    %again = memref.load %prompt[%index] : memref<64xi32>
    %result = arith.addi %again, %second : i32
    return %result : i32
  }
}
