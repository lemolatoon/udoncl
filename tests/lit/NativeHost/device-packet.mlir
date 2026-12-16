// RUN: %vrc-opt --vrc-lower-host-device-to-native --verify-each %s | %FileCheck %s
// RUN: %vrc-opt --vrc-schedule-udon-device-work="pre-launch-device-budget device-cost-budget=1" --vrc-lower-host-to-async %s | %FileCheck %s --check-prefix=SCHEDULED

module attributes {vrc.native_preserve_device_awaits} {
  func.func @run(%host_offset: i32, %bias: f32) -> i32 attributes {vrc.async_effect = "may_suspend"} {
    %zero = arith.constant 0 : i32
    %logical = arith.constant 1 : i32
    %length = arith.constant 16 : i32
    %output, %status = vrc.buffer_alloc %logical, %length {format = "rgba8_unorm", usage = "storage"} : (i32, i32) -> (!vrc.buffer, i32)
    %static = "vrc.static_buffer"() <{resource_id = 2 : i32, byte_size = 16 : i32}> : () -> !vrc.buffer
    %desc = vrc.dispatch_desc_create %bias {kernel_id = 4096 : i32, scalar_kinds = ["f32"]} : (f32) -> !vrc.dispatch_desc
    %event = vrc.dispatch %desc(%static, %output) {kernel_id = 4096 : i32, global_size = array<i32: 4, 1, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "f32", "buffer"], resource_accesses = ["read", "write"]} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %dispatched = vrc.await %event : (!vrc.event) -> i32
    %transfer = vrc.buffer_readback %output, %zero, %length, %host_offset : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    %copied = vrc.await %transfer : (!vrc.event) -> i32
    %release = vrc.buffer_release %output : (!vrc.buffer) -> i32
    return %release : i32
  }
}

// CHECK-LABEL: func.func @run
// CHECK: call @__vrc_native_device_allocate
// CHECK: %[[STATIC:.*]] = arith.constant -3 : i32
// CHECK: llvm.store %[[STATIC]]
// CHECK: arith.bitcast {{.*}} : f32 to i32
// CHECK: call @__vrc_native_device_dispatch
// CHECK: call @__vrc_native_device_wait
// CHECK: call @__vrc_native_device_readback
// CHECK: call @__vrc_native_device_wait
// CHECK: %[[RELEASE_TICKET:.*]] = call @__vrc_native_device_release
// CHECK-NEXT: %[[RELEASE_STATUS:.*]] = call @__vrc_native_device_wait(%[[RELEASE_TICKET]])
// CHECK-NEXT: return %[[RELEASE_STATUS]] : i32
// CHECK-NOT: !vrc.

// SCHEDULED-LABEL: async.func @run
// SCHEDULED: vrc.event_as_async {{.*}} {vrc.cooperative_checkpoint, vrc.device_work_budget_checkpoint}
// SCHEDULED: %[[DRAW:[0-9]+]] = vrc.dispatch %
// SCHEDULED: vrc.event_as_async %[[DRAW]]
