// RUN: %vrc-opt --verify-each %s > %t
// RUN: %vrc-opt --verify-each %t > %t.reparsed
// RUN: diff %t %t.reparsed
// RUN: %FileCheck %s < %t

// CHECK-LABEL: func.func @legacy(
// CHECK: = vrc.dispatch %
// CHECK-NOT: static_indices
// CHECK-LABEL: func.func @explicit(
// CHECK: = vrc.dispatch %
// CHECK-SAME: static_indices(
// CHECK-SAME: static_resource_positions = array<i32: 0>
// CHECK-NOT: static_indices(

module {
  func.func @legacy(%desc: !vrc.dispatch_desc, %output: !vrc.buffer) {
    %event = vrc.dispatch %desc(%output) {argument_kinds = ["buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 7 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["write"]} : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  }
  func.func @explicit(%desc: !vrc.dispatch_desc, %input: !vrc.buffer, %output: !vrc.buffer, %index: i32) {
    %event = vrc.dispatch %desc(%input, %output) static_indices(%index) {argument_kinds = ["buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 8 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write"], static_resource_positions = array<i32: 0>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, i32) -> !vrc.event
    return
  }
}
