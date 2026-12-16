// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=__vrc_shared_r_SystemInt32Array_n2_1' < %t

// CHECK-DAG: name = "__vrc_shared_r_SystemInt32Array_n2_0"
// CHECK-DAG: name = "__vrc_shared_r_SystemInt32Array_n3_0"

module {
  func.func @run() -> i32 attributes {
    vrc.export_id = 1 : i32,
    vrc.parameter_names = [],
    vrc.public_name = "Run"
  } {
    %left = func.call @left() : () -> i32
    %right = func.call @right() : () -> i32
    %sum = arith.addi %left, %right : i32
    return %sum : i32
  }
  func.func private @left() -> i32 {
    %values = memref.alloca() : memref<2xi32>
    %zero = arith.constant 0 : index
    %value = arith.constant 2 : i32
    memref.store %value, %values[%zero] : memref<2xi32>
    %result = memref.load %values[%zero] : memref<2xi32>
    return %result : i32
  }
  func.func private @right() -> i32 {
    %values = memref.alloca() : memref<3xi32>
    %zero = arith.constant 0 : index
    %value = arith.constant 3 : i32
    memref.store %value, %values[%zero] : memref<3xi32>
    %result = memref.load %values[%zero] : memref<3xi32>
    return %result : i32
  }
}
