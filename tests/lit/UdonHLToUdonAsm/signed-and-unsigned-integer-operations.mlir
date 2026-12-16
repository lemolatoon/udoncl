// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl,vrc-lower-udonhl-to-udonasm) --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: SystemConvert.__ToInt64__SystemInt32__SystemInt64
// CHECK-DAG: SystemInt64.__op_LogicalAnd__SystemInt64_SystemInt64__SystemInt64
// CHECK-DAG: SystemInt64.__op_LogicalXor__SystemInt64_SystemInt64__SystemInt64
// CHECK-DAG: SystemConvert.__ToInt32__SystemInt64__SystemInt32
// CHECK-DAG: SystemInt32.__op_GreaterThanOrEqual__SystemInt32_SystemInt32__SystemBoolean
// CHECK-DAG: SystemInt32.__op_LogicalXor__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemConvert.__ToUInt32__SystemInt64__SystemUInt32
// CHECK-DAG: SystemUInt32.__op_Division__SystemUInt32_SystemUInt32__SystemUInt32
// CHECK-DAG: SystemConvert.__ToInt64__SystemUInt32__SystemInt64
// CHECK-DAG: SystemInt32.__op_Multiplication__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: udonasm.jump_if_false

module {
  func.func @integer_ops(%value: i32, %other: i32) -> i32 attributes {vrc.export_id = 8 : i32} {
    %wide = arith.extsi %value : i32 to i64
    %mask = arith.constant 5 : i64
    %masked = arith.andi %wide, %mask : i64
    %narrow = arith.trunci %masked : i64 to i32
    %maximum = arith.maxsi %narrow, %other : i32
    %unsigned_maximum = arith.maxui %maximum, %value : i32
    %positive = arith.cmpi ugt, %unsigned_maximum, %value : i32
    %wide_positive = arith.cmpi ugt, %wide, %mask : i64
    %selected = arith.select %positive, %unsigned_maximum, %value : i32
    %product = arith.muli %selected, %other : i32
    %quotient = arith.divui %product, %other : i32
    %remainder = arith.remui %product, %other : i32
    %as_int = arith.extui %positive : i1 to i32
    %wide_as_int = arith.extui %wide_positive : i1 to i32
    %byte = arith.constant -1 : i8
    %signed_byte = arith.extsi %byte : i8 to i32
    %division_sum = arith.addi %quotient, %remainder : i32
    %sum = arith.addi %division_sum, %as_int : i32
    %sum2 = arith.addi %sum, %wide_as_int : i32
    %result = arith.addi %sum2, %signed_byte : i32
    return %result : i32
  }
}
