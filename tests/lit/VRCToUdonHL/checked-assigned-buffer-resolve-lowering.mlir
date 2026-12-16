// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-checked-assigned-buffer-resolves,vrc-lower-checked-assigned-buffer-resolves) %s > %t
// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-checked-assigned-buffer-resolves,vrc-lower-checked-assigned-buffer-resolves) %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=ABSENT < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t

// CHECK-DAG: "udonhl.ptrtoint"
// CHECK-DAG: "udonhl.load"
// CHECK-DAG: "udonhl.store"
// CHECK-DAG: arith.constant -38 : i32
// CHECK-DAG: builtin.unrealized_conversion_cast
// CHECK-DAG: cf.br
// ABSENT-NOT: checked_assigned_buffer_resolve
// COUNT1-COUNT-2: cf.cond_br
// COUNT1-NOT: cf.cond_br

module {
  func.func @run(%logical: !udonhl.ptr<0>) -> i32 {
    %four = arith.constant 4 : i32
    %output = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %assigned = "vrc.assigned_buffer"() {capacity_bytes = 16 : i64, format = "rgba8_unorm", resource_id = 3 : i32, texture_id = 2 : i32} : () -> !vrc.buffer
    %status = "udonhl.checked_assigned_buffer_resolve"(%logical, %assigned, %output) : (!udonhl.ptr<0>, !vrc.buffer, !udonhl.ptr<0>) -> i32
    return %status : i32
  }
}
