// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-materialize-static-physical-resolves,vrc-materialize-static-physical-resolves) %s > %t
// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-materialize-static-physical-resolves,vrc-materialize-static-physical-resolves) %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=ABSENT < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t

// CHECK-DAG: vrc.static_physical_resolve_materialization
// CHECK-DAG: materialized_count = 2 : i32
// CHECK-DAG: checked_count = 1 : i32
// CHECK-DAG: unresolved_count = 0 : i32
// CHECK-DAG: resource_id = 7 : i32
// CHECK-DAG: texture_id = 2 : i32
// CHECK-DAG: texture_id = 1 : i32
// CHECK-DAG: udonhl.checked_assigned_buffer_resolve
// CHECK-DAG: builtin.unrealized_conversion_cast
// CHECK-DAG: "udonhl.store"
// CHECK-DAG: arith.constant 0 : i32
// ABSENT-NOT: call @udonclResolvePhysicalBuffer
// COUNT1-COUNT-2: "vrc.assigned_buffer"
// COUNT1-NOT: "vrc.assigned_buffer"

module attributes {
  vrc.static_device_resource_inventory = {resources = [
    {capacity_bytes = 64 : i64, format = "rgba8_unorm", persistent = true, resource_id = 7 : i32, resource_kind = "allocation"},
    {capacity_bytes = 32 : i64, format = "rgba8_unorm", persistent = true, resource_id = 8 : i32, resource_kind = "allocation"}
  ], schema_version = 1 : i32},
  vrc.unity_texture_assignments = {assignments = [
    {capacity_bytes = 64 : i64, format = "rgba8_unorm", persistent = true, resource_id = 7 : i32, resource_kind = "allocation", texture_id = 2 : i32},
    {capacity_bytes = 32 : i64, format = "rgba8_unorm", persistent = true, resource_id = 8 : i32, resource_kind = "allocation", texture_id = 1 : i32}
  ], schema_version = 1 : i32}
} {
  func.func private @udonclResolvePhysicalBuffer(!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32

  func.func @Run(%proven: !udonhl.ptr<0>, %nullable: !udonhl.ptr<0>) attributes {udoncl.export} {
    %four = arith.constant 4 : i32
    %proven_token = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %proven_status = func.call @udonclResolvePhysicalBuffer(%proven, %proven_token) {
      vrc.static_device_operand_provenance = [{
        cases = [{call_path = [], may_be_null = false, resource_ids = [7 : i32], root = @Run, unknown = false}],
        index = 0 : i32
      }]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %proven_value = "udonhl.load"(%proven_token) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32

    %nullable_token = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %nullable_status = func.call @udonclResolvePhysicalBuffer(%nullable, %nullable_token) {
      vrc.static_device_operand_provenance = [{
        cases = [{call_path = [], may_be_null = true, resource_ids = [8 : i32], root = @Run, unknown = false}],
        index = 0 : i32
      }]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}
