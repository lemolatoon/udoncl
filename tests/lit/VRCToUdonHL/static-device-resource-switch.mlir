// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance %s > %t
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance --vrc-propagate-device-resource-provenance %s > %t.rerun
// RUN: diff %t %t.rerun
// RUN: %FileCheck %s < %t

// CHECK: cf.switch
// CHECK: resource_ids = [0 : i32]
// CHECK-SAME: index = 1 : i32
// CHECK: resource_ids = [1 : i32]
// CHECK-SAME: index = 2 : i32
// CHECK: resource_ids = [0 : i32]
// CHECK-SAME: index = 3 : i32
// CHECK: call @clReleaseMemObject(
// CHECK-SAME: vrc.static_device_operand_provenance
// CHECK-SAME: resource_ids = [0 : i32, 1 : i32]

module {
  func.func private @clCreateBuffer() -> i32
  func.func private @clReleaseMemObject(i32) -> i32

  func.func @RunSwitch(%selector: i32) attributes {udoncl.export} {
    %first = func.call @clCreateBuffer() : () -> i32
    %second = func.call @clCreateBuffer() : () -> i32
    cf.switch %selector : i32, [
      default: ^merge(%first : i32),
      0: ^merge(%second : i32),
      1: ^forward(%first : i32)
    ]
  ^forward(%value: i32):
    cf.br ^merge(%value : i32)
  ^merge(%selected: i32):
    %status = func.call @clReleaseMemObject(%selected) : (i32) -> i32
    return
  }
}
