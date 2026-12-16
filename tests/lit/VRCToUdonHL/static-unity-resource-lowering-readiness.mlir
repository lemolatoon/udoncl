// RUN: %vrc-opt --vrc-assess-static-unity-resource-lowering --split-input-file %s > %t
// RUN: %vrc-opt --vrc-assess-static-unity-resource-lowering --split-input-file %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t
// RUN: %FileCheck %s --check-prefix=COUNT2 < %t
// RUN: %FileCheck %s --check-prefix=COUNT3 < %t
// RUN: %FileCheck %s --check-prefix=COUNT4 < %t

// CHECK-DAG: dynamic_allocation_count = 1 : i32
// CHECK-DAG: dynamic_allocation_count = 2 : i32
// CHECK-DAG: dynamic_release_count = 1 : i32
// CHECK-DAG: typed_copy_count = 1 : i32
// CHECK-DAG: unresolved_typed_transfer_operand_count = 2 : i32
// COUNT1-COUNT-3: vrc.static_unity_resource_lowering_readiness
// COUNT1-NOT: vrc.static_unity_resource_lowering_readiness
// COUNT2-COUNT-2: resource_operands_ready = true
// COUNT2-NOT: resource_operands_ready = true
// COUNT3-COUNT-1: pool_replacement_ready = true
// COUNT3-NOT: pool_replacement_ready = true
// COUNT4-COUNT-2: pool_replacement_ready = false
// COUNT4-NOT: pool_replacement_ready = false

module attributes {
  vrc.static_kernel_bindings = {candidate_count = 1 : i32, schema_version = 1 : i32, snapshot_count = 1 : i32, unresolved_count = 0 : i32},
  vrc.static_dispatch_resource_materialization = {candidate_dispatch_count = 1 : i32, materialized_operand_count = 1 : i32, schema_version = 1 : i32, snapshotted_dispatch_count = 1 : i32, unresolved_dispatch_count = 0 : i32, unresolved_operand_count = 0 : i32},
  vrc.static_unity_buffer_layout_plan = {blocker_count = 0 : i32, ready = true, schema_version = 1 : i32}
} {
  func.func @ready() {
    %buffer = "vrc.assigned_buffer"() {capacity_bytes = 4 : i64, format = "rgba8_unorm", resource_id = 0 : i32, texture_id = 1 : i32} : () -> !vrc.buffer
    %descriptor = vrc.dispatch_desc_create {kernel_id = 1 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %event = vrc.dispatch %descriptor(%buffer) {argument_kinds = ["buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 1 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["write"], vrc.static_kernel_binding_snapshot = {schema_version = 1 : i32}} : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  }
}

// -----

module attributes {
  vrc.static_unity_buffer_layout_plan = {blocker_count = 0 : i32, buffers = [], ready = true, schema_version = 1 : i32}
} {
  func.func private @allocate(i32, i32) -> (!vrc.buffer, i32) attributes {vrc.format = "rgba8_unorm", vrc.intrinsic = "buffer_alloc", vrc.usage = "storage"}
  func.func private @copy(!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event attributes {vrc.intrinsic = "buffer_copy"}
  func.func @typed_runtime_calls() {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %four = arith.constant 4 : i32
    %source, %source_status = func.call @allocate(%one, %four) : (i32, i32) -> (!vrc.buffer, i32)
    %destination, %destination_status = func.call @allocate(%two, %four) : (i32, i32) -> (!vrc.buffer, i32)
    %event = func.call @copy(%source, %destination, %zero, %zero, %four) : (!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event
    return
  }
}

// -----

module attributes {
  vrc.static_kernel_bindings = {candidate_count = 1 : i32, schema_version = 1 : i32, snapshot_count = 1 : i32, unresolved_count = 0 : i32},
  vrc.static_dispatch_resource_materialization = {candidate_dispatch_count = 1 : i32, materialized_operand_count = 1 : i32, schema_version = 1 : i32, snapshotted_dispatch_count = 1 : i32, unresolved_dispatch_count = 0 : i32, unresolved_operand_count = 0 : i32},
  vrc.static_unity_buffer_layout_plan = {blocker_count = 0 : i32, ready = true, schema_version = 1 : i32}
} {
  func.func @resource_ready_pool_blocked() {
    %one = arith.constant 1 : i32
    %four = arith.constant 4 : i32
    %dynamic, %status = vrc.buffer_alloc %one, %four {format = "rgba8_unorm", usage = "storage"} : (i32, i32) -> (!vrc.buffer, i32)
    %released = vrc.buffer_release %dynamic : (!vrc.buffer) -> i32
    %buffer = "vrc.assigned_buffer"() {capacity_bytes = 4 : i64, format = "rgba8_unorm", resource_id = 0 : i32, texture_id = 1 : i32} : () -> !vrc.buffer
    %descriptor = vrc.dispatch_desc_create {kernel_id = 1 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %event = vrc.dispatch %descriptor(%buffer) {argument_kinds = ["buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 1 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["write"], vrc.static_kernel_binding_snapshot = {schema_version = 1 : i32}} : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  }
}
