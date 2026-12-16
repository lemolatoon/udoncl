// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance --vrc-resolve-static-kernel-bindings %s > %t
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance --vrc-resolve-static-kernel-bindings %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s < %t

// CHECK: vrc.static_kernel_bindings =
// CHECK-SAME: snapshot_count = 2 : i32
// CHECK: %c3_i32)
// CHECK-SAME: vrc.static_kernel_binding_snapshot = {kernel_id = 7 : i32, profile = "fixture", resources = [
// CHECK-SAME: operand_index = 0 : i32, resource_id = 0 : i32
// CHECK-SAME: operand_index = 1 : i32, resource_id = 1 : i32
// CHECK-SAME: operand_index = 2 : i32, type = i32
// CHECK: %c5_i32)
// CHECK-SAME: vrc.static_kernel_binding_snapshot = {kernel_id = 7 : i32, profile = "fixture", resources = [
// CHECK-SAME: operand_index = 0 : i32, resource_id = 0 : i32
// CHECK-SAME: operand_index = 1 : i32, resource_id = 2 : i32
// CHECK-SAME: operand_index = 2 : i32, type = i32

module {
  func.func private @clCreateBuffer() -> i32
  func.func private @enqueue(%input: i32, %output: i32, %scale: i32) -> i32 attributes {
    vrc.device_dispatch_contract = {
      kernel_id = 7 : i32,
      profile = "fixture",
      resource_operands = [
        {access = "read", index = 0 : i32},
        {access = "write", index = 1 : i32}
      ],
      scalar_operands = array<i32: 2>
    },
    vrc.device_resource_operands = [
      {access = "read", capture = "none", index = 0 : i32},
      {access = "write", capture = "none", index = 1 : i32}
    ]
  }

  func.func @Run() attributes {udoncl.export} {
    %input = func.call @clCreateBuffer() : () -> i32
    %first_output = func.call @clCreateBuffer() : () -> i32
    %second_output = func.call @clCreateBuffer() : () -> i32
    %first_scale = arith.constant 3 : i32
    %second_scale = arith.constant 5 : i32
    %first = func.call @enqueue(%input, %first_output, %first_scale) : (i32, i32, i32) -> i32
    %second = func.call @enqueue(%input, %second_output, %second_scale) : (i32, i32, i32) -> i32
    return
  }
}
