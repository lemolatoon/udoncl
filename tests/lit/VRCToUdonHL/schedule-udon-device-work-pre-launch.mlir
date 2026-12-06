// RUN: %vrc-opt --vrc-schedule-udon-device-work="pre-launch-device-budget device-cost-budget=10 host-cost-budget=4096 fragment-weight=1" %s | %FileCheck %s
// RUN: %vrc-opt --vrc-schedule-udon-device-work="pre-launch-device-budget device-cost-budget=10 host-cost-budget=4096 fragment-weight=1" --vrc-lower-host-to-async --async-func-to-async-runtime --vrc-prepare-udon-async-runtime --vrc-discover-host-rematerialization --vrc-allocate-host-storage --vrc-lower-udon-async-runtime %s | %FileCheck %s --check-prefix=ASYNC

// An explicit work budget is checked at command issue even when the source
// batch has no intermediate waits. These two launches cost 4 and 6, so they
// fit in the same cooperative Host slice. The next two-unit copy cannot fit.
// A slice is an invocation or continuation of the Host, not a Unity frame.
// CHECK-LABEL: func.func @exact_fit(
// CHECK: arith.constant 6 : i32
// CHECK-NEXT: arith.cmpi sgt,
// CHECK-NEXT: cf.cond_br
// CHECK: vrc.device_work_budget_checkpoint
// CHECK: vrc.dispatch
// CHECK: arith.addi
// CHECK: udonhl.address_of @__udoncl_slice_host_cost
// CHECK: "udonhl.store"
// CHECK: arith.constant 4 : i32
// CHECK-NEXT: arith.cmpi sgt,
// CHECK-NEXT: cf.cond_br
// CHECK: vrc.device_work_budget_checkpoint
// CHECK: vrc.dispatch
// CHECK: arith.constant 8 : i32
// CHECK-NEXT: arith.cmpi sgt,
// CHECK-NEXT: cf.cond_br
// CHECK: vrc.device_work_budget_checkpoint
// CHECK: vrc.buffer_copy
// CHECK-NOT: vrc.await
// CHECK: return
// Async storage must carry the captured scalar rather than replacing the
// descriptor with an integer spill. The Udon backend requires each dispatch
// to reference the defining descriptor operation.
// ASYNC-LABEL: func.func @exact_fit(
// ASYNC-NOT: udonhl.spill_load {{.*}} : !vrc.dispatch_desc
// ASYNC: %[[DESC_FIRST:.+]] = vrc.dispatch_desc_create
// ASYNC-NOT: udonhl.spill_load {{.*}} : !vrc.dispatch_desc
// ASYNC: %{{.+}} = vrc.dispatch %[[DESC_FIRST]](
// ASYNC-NOT: udonhl.spill_load {{.*}} : !vrc.dispatch_desc
// ASYNC: %[[DESC_SECOND:.+]] = vrc.dispatch_desc_create
// ASYNC-NOT: udonhl.spill_load {{.*}} : !vrc.dispatch_desc
// ASYNC: %{{.+}} = vrc.dispatch %[[DESC_SECOND]](
func.func @exact_fit(%buffer: !vrc.buffer, %target: !vrc.buffer, %scalar: i32) -> i32 attributes {vrc.async_effect = "may_suspend", vrc.export_id = 1 : i32, vrc.parameter_names = ["buffer", "target", "scalar"], vrc.public_name = "ExactFit"} {
  %zero = arith.constant 0 : i32
  %four = arith.constant 4 : i32
  %desc = vrc.dispatch_desc_create %scalar {kernel_id = 1 : i32, scalar_kinds = ["i32"]} : (i32) -> !vrc.dispatch_desc
  %first = vrc.dispatch %desc(%buffer, %target) {argument_kinds = ["buffer", "buffer", "i32"], resource_accesses = ["read", "write"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 2, 1, 1>, kernel_id = 1 : i32, local_size = array<i32: 1, 1, 1>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  %second = vrc.dispatch %desc(%target, %buffer) {argument_kinds = ["buffer", "buffer", "i32"], resource_accesses = ["read", "write"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 3, 1, 1>, kernel_id = 1 : i32, local_size = array<i32: 1, 1, 1>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  %copy = vrc.buffer_copy %buffer, %target, %zero, %zero, %four : (!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event
  return %zero : i32
}

// Branch and backedge transfers retain the running counter. Checks load the
// counter at each site, including a join with no intermediate source waits.
// CHECK-LABEL: func.func @loop_join(
// CHECK: cf.cond_br %{{.*}}, ^[[LEFT:bb[0-9]+]], ^[[RIGHT:bb[0-9]+]]
// CHECK: ^[[LEFT]]:
// CHECK: udonhl.address_of @__udoncl_slice_device_cost
// CHECK: arith.constant 6 : i32
// CHECK-NEXT: arith.cmpi sgt,
// CHECK: vrc.buffer_fill
// CHECK: cf.br ^[[JOIN:bb[0-9]+]]
// CHECK: ^[[RIGHT]]:
// CHECK: udonhl.address_of @__udoncl_slice_device_cost
// CHECK: arith.constant 3 : i32
// CHECK-NEXT: arith.cmpi sgt,
// CHECK: vrc.buffer_fill
// CHECK: cf.br ^[[JOIN]]
// CHECK: ^[[JOIN]]:
// CHECK: udonhl.address_of @__udoncl_slice_device_cost
// CHECK: arith.constant 8 : i32
// CHECK-NEXT: arith.cmpi sgt,
// CHECK: vrc.buffer_copy
// CHECK: cf.cond_br %{{.*}}, ^{{bb[0-9]+}}, ^{{bb[0-9]+}}
func.func @loop_join(%buffer: !vrc.buffer, %target: !vrc.buffer, %side: i1, %repeat: i1) -> i32 attributes {vrc.async_effect = "may_suspend", vrc.export_id = 2 : i32, vrc.parameter_names = ["buffer", "target", "side", "repeat"], vrc.public_name = "LoopJoin"} {
  %zero = arith.constant 0 : i32
  %four = arith.constant 4 : i32
  %sixteen = arith.constant 16 : i32
  %twenty_eight = arith.constant 28 : i32
  cf.br ^loop
^loop:
  cf.cond_br %side, ^left, ^right
^left:
  %left_event = vrc.buffer_fill %buffer, %zero, %sixteen, %four, %four : (!vrc.buffer, i32, i32, i32, i32) -> !vrc.event
  cf.br ^join
^right:
  %right_event = vrc.buffer_fill %buffer, %zero, %twenty_eight, %four, %four : (!vrc.buffer, i32, i32, i32, i32) -> !vrc.event
  cf.br ^join
^join:
  %copy = vrc.buffer_copy %buffer, %target, %zero, %zero, %four : (!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event
  cf.cond_br %repeat, ^loop, ^exit
^exit:
  return %zero : i32
}

// Oversized work must run alone: wait before it if there is earlier Device
// work in this slice, and separate it from subsequent commands even without
// an original await. The distinct upload event remains a real wait.
// CHECK-LABEL: func.func @oversized(
// CHECK: vrc.buffer_fill
// CHECK: udonhl.address_of @__udoncl_slice_device_cost
// CHECK: arith.constant 0 : i32
// CHECK-NEXT: arith.cmpi sgt,
// CHECK-NEXT: cf.cond_br
// CHECK: vrc.device_work_budget_checkpoint
// CHECK: vrc.buffer_fill
// CHECK: vrc.device_work_budget_checkpoint
// CHECK: %[[UPLOAD:.+]] = vrc.buffer_upload
// CHECK-NEXT: %[[STATUS:.+]] = vrc.await %[[UPLOAD]] :
// CHECK: udonhl.address_of @__udoncl_slice_device_cost
// CHECK: vrc.buffer_fill
// CHECK: return %[[STATUS]]
func.func @oversized(%buffer: !vrc.buffer, %pointer: i32) -> i32 attributes {vrc.async_effect = "may_suspend", vrc.export_id = 3 : i32, vrc.parameter_names = ["buffer", "pointer"], vrc.public_name = "Oversized"} {
  %zero = arith.constant 0 : i32
  %four = arith.constant 4 : i32
  %forty_four = arith.constant 44 : i32
  %prior = vrc.buffer_fill %buffer, %zero, %four, %pointer, %four : (!vrc.buffer, i32, i32, i32, i32) -> !vrc.event
  %large = vrc.buffer_fill %buffer, %zero, %forty_four, %pointer, %four : (!vrc.buffer, i32, i32, i32, i32) -> !vrc.event
  %upload = vrc.buffer_upload %buffer, %zero, %four, %pointer : (!vrc.buffer, i32, i32, i32) -> !vrc.event
  %result = vrc.await %upload : (!vrc.event) -> i32
  %following = vrc.buffer_fill %buffer, %zero, %four, %pointer, %four : (!vrc.buffer, i32, i32, i32, i32) -> !vrc.event
  return %result : i32
}

// A synchronous function cannot gain a continuation or change its ABI.
// CHECK-LABEL: func.func @sync(
// CHECK-NOT: udonhl.
// CHECK: vrc.buffer_fill
// CHECK-NEXT: return
func.func @sync(%buffer: !vrc.buffer, %pointer: i32) {
  %zero = arith.constant 0 : i32
  %four = arith.constant 4 : i32
  %event = vrc.buffer_fill %buffer, %zero, %four, %pointer, %four : (!vrc.buffer, i32, i32, i32, i32) -> !vrc.event
  return
}
