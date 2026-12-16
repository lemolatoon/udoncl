// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK: udonasm.push "__vrc_internal_bank_{{[0-9]+}}_return"
// CHECK-NEXT: udonasm.copy
// CHECK-NEXT: udonasm.jump {{[0-9]+}}
// CHECK-NEXT: udonasm.push "__vrc_internal_bank_{{[0-9]+}}_result_SystemInt32"
// CHECK-NEXT: udonasm.push "__vrc_shared_r_SystemInt32_{{[0-9]+}}"
// CHECK-NEXT: udonasm.copy
// CHECK: udonasm.push "__vrc_constant_0"
// CHECK: SystemInt32Array.__Get__SystemInt32__SystemInt32

module attributes {vrc.async_stage = "udon-static-v1"} {
  "udonhl.global"() <{sym_name = "value", storage_type = i32, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @run() -> i32 attributes {
    vrc.export_id = 3 : i32,
    vrc.parameter_names = [],
    vrc.public_name = "RunRawAddressAfterCall"
  } {
    %address = udonhl.address_of @value : !udonhl.ptr<0>
    %ignored = func.call @helper() : () -> i32
    %byte = "udonhl.load"(%address) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    %result = arith.extui %byte : i8 to i32
    return %result : i32
  }
  func.func private @helper() -> i32 {
    %value = arith.constant 7 : i32
    return %value : i32
  }
}
