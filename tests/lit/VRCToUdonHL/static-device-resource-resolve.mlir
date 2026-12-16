// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance %s > %t
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance --vrc-propagate-device-resource-provenance %s > %t.rerun
// RUN: diff %t %t.rerun
// RUN: %FileCheck %s < %t

// CHECK: call @udonclResolvePhysicalBuffer(
// CHECK-SAME: vrc.static_device_operand_provenance
// CHECK-SAME: resource_ids = [0 : i32]
// CHECK-SAME: index = 0 : i32
// CHECK-NOT: vrc.static_device_result_provenance

module {
  func.func private @udonclCreateBufferForQueue() -> !udonhl.ptr<0>
  func.func private @udonclResolvePhysicalBuffer(!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32

  func.func @Run() attributes {udoncl.export} {
    %buffer = func.call @udonclCreateBufferForQueue() : () -> !udonhl.ptr<0>
    %four = arith.constant 4 : i32
    %token = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %status = func.call @udonclResolvePhysicalBuffer(%buffer, %token) : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}
