// RUN: %vrc-opt --vrc-build-static-device-resource-inventory --vrc-allocate-unity-textures --split-input-file %s > %t
// RUN: %vrc-opt --vrc-build-static-device-resource-inventory --vrc-allocate-unity-textures --split-input-file %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s < %t

// CHECK: module attributes {udoncl.onnx_binding
// CHECK-SAME: vrc.static_device_resource_inventory =
// CHECK-SAME: resource_id = 2 : i32
// CHECK-SAME: binding_capacity_bytes = 32 : i64
// CHECK-SAME: logical_bytes = 0 : i64
// CHECK-SAME: persistent = true, public = true, public_access = "input"
// CHECK-SAME: resource_id = 5 : i32
// CHECK-SAME: resource_id = 9 : i32
// CHECK-SAME: vrc.unity_texture_assignments =
// CHECK-SAME: resource_id = 2 : i32, resource_kind = "allocation", texture_id = 1 : i32
// CHECK-SAME: resource_id = 5 : i32, resource_kind = "allocation", texture_id = 2 : i32
// CHECK-SAME: resource_id = 9 : i32, resource_kind = "allocation", texture_id = 3 : i32
// CHECK: module attributes {
// CHECK-SAME: public = false, resource_id = 4 : i32
// CHECK-SAME: resource_id = 4 : i32, resource_kind = "allocation", texture_id = 1 : i32

module attributes {
  udoncl.onnx_binding = {},
  vrc.static_device_resource_discovery = {contexts = [{context_id = 9 : i32}, {context_id = 2 : i32}, {context_id = 5 : i32}], schema_version = 1 : i32},
  vrc.static_device_resource_requirements = {resources = [
    {capacity_bytes = 96 : i64, format = "rgba8_unorm", memory_flags = 1 : i64, resource_id = 9 : i32, resource_kind = "allocation", usage = "storage"},
    {capacity_bytes = 16 : i64, format = "rgba8_unorm", memory_flags = 4 : i64, resource_id = 2 : i32, resource_kind = "allocation", usage = "storage"},
    {capacity_bytes = 64 : i64, format = "rgba8_unorm", memory_flags = 2 : i64, resource_id = 5 : i32, resource_kind = "allocation", usage = "storage"}
  ], schema_version = 1 : i32},
  vrc.static_device_resource_persistence = {resources = [
    {persistent = true, resource_id = 9 : i32, resource_kind = "allocation"},
    {persistent = false, resource_id = 5 : i32, resource_kind = "allocation"},
    {persistent = false, resource_id = 2 : i32, resource_kind = "allocation"}
  ], schema_version = 1 : i32},
  vrc.static_device_resource_public_bindings = {resources = [
    {capacity_bytes = 32 : i64, data_type = "int64", logical_bytes = 0 : i64, name = "tokens", public_index = 1 : i32, public_access = "input", resource_id = 5 : i32, resource_kind = "allocation"}
  ], schema_version = 1 : i32}
} {
}

// -----

module attributes {
  vrc.static_device_resource_discovery = {contexts = [{context_id = 4 : i32}], schema_version = 1 : i32},
  vrc.static_device_resource_requirements = {resources = [
    {capacity_bytes = 20 : i64, format = "rgba8_unorm", memory_flags = 1 : i64, resource_id = 4 : i32, resource_kind = "allocation", usage = "storage"}
  ], schema_version = 1 : i32},
  vrc.static_device_resource_persistence = {resources = [
    {persistent = false, resource_id = 4 : i32, resource_kind = "allocation"}
  ], schema_version = 1 : i32}
} {
}
