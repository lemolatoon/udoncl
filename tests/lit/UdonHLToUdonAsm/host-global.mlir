// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl,vrc-lower-udonhl-to-udonasm) --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=memref.global' '--implicit-check-not=memref.get_global' < %t

// CHECK-DAG: name = "__vrc_global_bank_f32"
// CHECK-DAG: typed_global_arrays = [{element_type = "SystemSingle", length = 4 : i64
// CHECK-DAG: name = "__vrc_typed_bank_base"
// CHECK-DAG: name = "__vrc_globals_initialized"
// CHECK-DAG: SystemSingleArray.__ctor__SystemInt32__SystemSingleArray
// CHECK-DAG: SystemSingleArray.__Set__SystemInt32_SystemSingle__SystemVoid
// CHECK-DAG: SystemSingleArray.__Get__SystemInt32__SystemSingle
// CHECK-DAG: udonasm.jump_if_false

module {
  memref.global "private" @weights : memref<2xf32> = dense<[1.0, 2.0]>
  memref.global "private" @bias : memref<2xf32> = dense<[3.0, 4.0]>
  func.func @read_weight() -> f32 attributes {vrc.export_id = 1 : i32} {
    %weights = memref.get_global @weights : memref<2xf32>
    %bias = memref.get_global @bias : memref<2xf32>
    %index = arith.constant 1 : index
    %value = memref.load %weights[%index] : memref<2xf32>
    %bias_value = memref.load %bias[%index] : memref<2xf32>
    %result = arith.addf %value, %bias_value : f32
    return %result : f32
  }
}
