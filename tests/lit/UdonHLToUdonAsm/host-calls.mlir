// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: name = "__vrc_internal_bank_0_return"
// CHECK-DAG: type = "SystemUInt32"
// CHECK-DAG: udonasm.jump_indirect "__vrc_internal_bank_0_return"
// CHECK-DAG: SystemInt32Array.__ctor__SystemInt32__SystemInt32Array
// CHECK-DAG: SystemInt32Array.__Get__SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid
// CHECK-DAG: SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32

module attributes {vrc.host_stage = "udonhl"} {
  func.func @call_double(%value: i32) -> i32 attributes {
    vrc.export_id = 1 : i32
  } {
    %result = udonhl.call @double(%value) {call_policy = #udonhl<call_policy normal>} : (i32) -> i32
    return %result : i32
  }
  func.func private @double(%value: i32) -> i32 {
    %values = memref.alloca() : memref<2xi32>
    %zero = arith.constant 0 : index
    memref.store %value, %values[%zero] : memref<2xi32>
    %stored = memref.load %values[%zero] : memref<2xi32>
    %result = arith.addi %stored, %stored : i32
    return %result : i32
  }
}
