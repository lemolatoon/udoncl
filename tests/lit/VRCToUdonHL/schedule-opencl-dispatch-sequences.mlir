// RUN: %vrc-opt --vrc-schedule-udon-device-work="pre-launch-device-budget device-cost-budget=300 fragment-weight=16 track-issued-device-work=true" %s | %FileCheck %s

// The logical enqueues cost more than a frame. Charge every issued part and
// admit each enqueue once, before its first draw, so none can publish partial
// results across frames. In-place copy-back stays inside the same admission.
// CHECK: vrc.device_work_static_cost = {commands = 9 : i64, device = 2448 : i64,
// CHECK-LABEL: func.func @write_two_outputs
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.await {{.*}}vrc.cooperative_checkpoint
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.dispatch {{.*}}vrc.issued_device_work = 272 : i64, vrc.opencl_dispatch_sequence = array<i32: 1, 0, 2>
// CHECK: arith.constant 272 : i32
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.dispatch {{.*}}vrc.issued_device_work = 272 : i64, vrc.opencl_dispatch_sequence = array<i32: 1, 1, 2>
// CHECK: arith.constant 272 : i32
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: return

// CHECK-LABEL: func.func @write_in_place
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.await {{.*}}vrc.cooperative_checkpoint
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.dispatch {{.*}}vrc.issued_device_work = 272 : i64, vrc.opencl_dispatch_sequence = array<i32: 2, 0, 2>
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.buffer_copy {{.*}}vrc.issued_device_work = 272 : i64, vrc.opencl_dispatch_sequence = array<i32: 2, 1, 2>
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: call @udoncl_finish_enqueue
// CHECK: return

// CHECK-LABEL: func.func @reduce_in_banks
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.await {{.*}}vrc.cooperative_checkpoint
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.dispatch {{.*}}vrc.issued_device_work = 272 : i64, vrc.opencl_dispatch_sequence = array<i32: 3, 0, 5>
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.dispatch {{.*}}vrc.issued_device_work = 272 : i64, vrc.opencl_dispatch_sequence = array<i32: 3, 1, 5>
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.dispatch {{.*}}vrc.issued_device_work = 272 : i64, vrc.opencl_dispatch_sequence = array<i32: 3, 2, 5>
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.dispatch {{.*}}vrc.issued_device_work = 272 : i64, vrc.opencl_dispatch_sequence = array<i32: 3, 3, 5>
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: vrc.dispatch {{.*}}vrc.issued_device_work = 272 : i64, vrc.opencl_dispatch_sequence = array<i32: 3, 4, 5>
// CHECK-NOT: vrc.cooperative_checkpoint
// CHECK: return

module {
  func.func private @udoncl_finish_enqueue() -> i32

  func.func @write_two_outputs(%input: !vrc.buffer, %first: !vrc.buffer, %second: !vrc.buffer) attributes {vrc.async_effect = "may_suspend"} {
    %first_desc = vrc.dispatch_desc_create {kernel_id = 1 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %second_desc = vrc.dispatch_desc_create {kernel_id = 2 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %first_event = vrc.dispatch %first_desc(%input, %first) {kernel_id = 1 : i32, global_size = array<i32: 16, 1, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer"], resource_accesses = ["read", "write"], vrc.opencl_dispatch_sequence = array<i32: 1, 0, 2>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %second_event = vrc.dispatch %second_desc(%input, %second) {kernel_id = 2 : i32, global_size = array<i32: 16, 1, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer"], resource_accesses = ["read", "write"], vrc.opencl_dispatch_sequence = array<i32: 1, 1, 2>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }

  func.func @write_in_place(%input: !vrc.buffer, %scratch: !vrc.buffer) -> i32 attributes {vrc.async_effect = "may_suspend"} {
    %zero = arith.constant 0 : i32
    %length = arith.constant 64 : i32
    %desc = vrc.dispatch_desc_create {kernel_id = 3 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %draw = vrc.dispatch %desc(%input, %scratch) {kernel_id = 3 : i32, global_size = array<i32: 16, 1, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer"], resource_accesses = ["read", "write"], vrc.opencl_dispatch_sequence = array<i32: 2, 0, 2>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %copy = vrc.buffer_copy %scratch, %input, %zero, %zero, %length {vrc.opencl_dispatch_sequence = array<i32: 2, 1, 2>} : (!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event
    %status = call @udoncl_finish_enqueue() : () -> i32
    return %status : i32
  }

  func.func @reduce_in_banks(%input: !vrc.buffer, %scratch: !vrc.buffer, %output: !vrc.buffer) attributes {vrc.async_effect = "may_suspend"} {
    %bank = vrc.dispatch_desc_create {kernel_id = 4 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %result = vrc.dispatch_desc_create {kernel_id = 5 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %a = vrc.dispatch %bank(%input, %scratch) {kernel_id = 4 : i32, global_size = array<i32: 16, 1, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer"], resource_accesses = ["read", "write"], vrc.opencl_dispatch_sequence = array<i32: 3, 0, 5>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %b = vrc.dispatch %bank(%input, %scratch) {kernel_id = 4 : i32, global_size = array<i32: 16, 1, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer"], resource_accesses = ["read", "write"], vrc.opencl_dispatch_sequence = array<i32: 3, 1, 5>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %c = vrc.dispatch %bank(%input, %scratch) {kernel_id = 4 : i32, global_size = array<i32: 16, 1, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer"], resource_accesses = ["read", "write"], vrc.opencl_dispatch_sequence = array<i32: 3, 2, 5>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %d = vrc.dispatch %bank(%input, %scratch) {kernel_id = 4 : i32, global_size = array<i32: 16, 1, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer"], resource_accesses = ["read", "write"], vrc.opencl_dispatch_sequence = array<i32: 3, 3, 5>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %e = vrc.dispatch %result(%scratch, %output) {kernel_id = 5 : i32, global_size = array<i32: 16, 1, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer"], resource_accesses = ["read", "write"], vrc.opencl_dispatch_sequence = array<i32: 3, 4, 5>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
}
