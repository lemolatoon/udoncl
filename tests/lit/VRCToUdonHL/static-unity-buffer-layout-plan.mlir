// RUN: %vrc-opt --vrc-plan-static-unity-buffer-layout --split-input-file %s > %t
// RUN: %vrc-opt --vrc-plan-static-unity-buffer-layout --split-input-file %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t

// CHECK-DAG: planned_count = 2 : i32
// CHECK-DAG: legacy_configured_count = 3 : i32
// CHECK-DAG: removable_legacy_count = 1 : i32
// CHECK-DAG: ready = true
// CHECK-DAG: heap_slot = "__udoncl_buffer_1"
// CHECK-DAG: data_type = "float32"
// CHECK-DAG: logical_bytes = 12 : i64
// CHECK-DAG: name = "samples"
// CHECK-DAG: public_access = "input", public_index = 0 : i32
// CHECK-DAG: planned_count = 1 : i32
// CHECK-DAG: unresolved_public_count = 1 : i32
// CHECK-DAG: ready = false
// COUNT1-COUNT-2: vrc.static_unity_buffer_layout_plan
// COUNT1-NOT: vrc.static_unity_buffer_layout_plan

module attributes {
  vrc.static_device_resource_inventory = {schema_version = 1 : i32, resources = [
    {capacity_bytes = 16 : i64, data_type = "float32", format = "rgba8_unorm", logical_bytes = 12 : i64, name = "samples", persistent = true, public = true, public_access = "input", resource_id = 0 : i32, resource_kind = "allocation"},
    {capacity_bytes = 32 : i64, format = "rgba8_unorm", persistent = true, public = false, resource_id = 1 : i32, resource_kind = "allocation"}
  ]},
  vrc.unity_texture_assignments = {schema_version = 1 : i32, assignments = [
    {capacity_bytes = 16 : i64, format = "rgba8_unorm", persistent = true, public = true, public_access = "input", resource_id = 0 : i32, resource_kind = "allocation", texture_id = 1 : i32},
    {capacity_bytes = 32 : i64, format = "rgba8_unorm", persistent = true, public = false, resource_id = 1 : i32, resource_kind = "allocation", texture_id = 2 : i32}
  ]},
  vrc.static_public_resource_aliases = {schema_version = 1 : i32, resolved_count = 1 : i32, aliases = [
    {public_access = "input", public_index = 0 : i32, resource_id = 0 : i32, resource_kind = "allocation", texture_id = 1 : i32}
  ]},
  vrc.static_unity_buffer_reconciliation = {schema_version = 1 : i32, buffers = [{}, {}, {}], configured_count = 3 : i32, resolved_alias_count = 1 : i32, unresolved_private_count = 2 : i32, unresolved_public_count = 0 : i32, unused_alias_count = 0 : i32}
} {
}

// -----

module attributes {
  vrc.static_device_resource_inventory = {schema_version = 1 : i32, resources = [
    {capacity_bytes = 64 : i64, format = "rgba8_unorm", persistent = true, public = false, resource_id = 0 : i32, resource_kind = "allocation"}
  ]},
  vrc.unity_texture_assignments = {schema_version = 1 : i32, assignments = [
    {capacity_bytes = 64 : i64, format = "rgba8_unorm", persistent = true, public = false, resource_id = 0 : i32, resource_kind = "allocation", texture_id = 1 : i32}
  ]},
  vrc.static_public_resource_aliases = {schema_version = 1 : i32, resolved_count = 0 : i32, aliases = []},
  vrc.static_unity_buffer_reconciliation = {schema_version = 1 : i32, buffers = [{}, {}], configured_count = 2 : i32, resolved_alias_count = 0 : i32, unresolved_private_count = 1 : i32, unresolved_public_count = 1 : i32, unused_alias_count = 0 : i32}
} {
}
