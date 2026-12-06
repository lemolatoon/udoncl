// RUN: %vrc-opt --vrc-discover-static-device-resource-pipeline --vrc-reconcile-static-unity-buffers --vrc-plan-static-unity-buffer-layout %s | %FileCheck %s

// A compact private allocation keeps its exact physical shape through
// context discovery and binding layout. Another equally sized allocation
// retains the ordinary layout policy.
// CHECK: vrc.static_device_resource_discovery = {contexts = [{allocation_site = {{[^}]+}}}, call_path = [], compact_texture_shape = array<i32: 8192, 1>
// CHECK-SAME: vrc.static_unity_buffer_layout_plan = {{.*}}capacity_bytes = 32768 : i64{{.*}}resource_id = 0 : i32, resource_kind = "allocation", texture_height = 1 : i32, texture_id = 1 : i32, texture_width = 8192 : i32
// CHECK-SAME: capacity_bytes = 32768 : i64{{.*}}resource_id = 1 : i32, resource_kind = "allocation", texture_id = 2 : i32
module attributes {vrc.unity_configured_buffers = {schema_version = 1 : i32, buffers = []}} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "window"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "regular"}> : () -> ()
  func.func private @clCreateBuffer(!udonhl.ptr<0>, i64, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> !udonhl.ptr<0>

  func.func @Initialize(%context: !udonhl.ptr<0>) attributes {udoncl.export} {
    %flags = arith.constant 1 : i64
    %bytes = arith.constant 32768 : i32
    %zero = arith.constant 0 : i32
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %compact = call @clCreateBuffer(%context, %flags, %bytes, %null, %null) {vrc.compact_unity_texture_shape = array<i32: 8192, 1>} : (!udonhl.ptr<0>, i64, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> !udonhl.ptr<0>
    %ordinary = call @clCreateBuffer(%context, %flags, %bytes, %null, %null) : (!udonhl.ptr<0>, i64, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> !udonhl.ptr<0>
    %windowSlot = udonhl.address_of @window : !udonhl.ptr<0>
    %regularSlot = udonhl.address_of @regular : !udonhl.ptr<0>
    "udonhl.store"(%compact, %windowSlot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    "udonhl.store"(%ordinary, %regularSlot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
}
