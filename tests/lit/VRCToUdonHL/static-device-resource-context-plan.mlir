// RUN: %vrc-opt --vrc-plan-static-device-resource-context-specialization --split-input-file %s > %t
// RUN: %vrc-opt --vrc-plan-static-device-resource-context-specialization --split-input-file %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t

// CHECK-DAG: context_count = 3 : i32
// CHECK-DAG: allocation_site_count = 2 : i32
// CHECK-DAG: singleton_site_count = 1 : i32
// CHECK-DAG: shared_site_count = 1 : i32
// CHECK-DAG: required_clone_count = 1 : i32
// CHECK-DAG: disposition = "clone_per_context"
// CHECK-DAG: resource_ids = array<i32: 0, 1>
// CHECK-DAG: disposition = "singleton"
// CHECK-DAG: resource_ids = array<i32: 2>
// CHECK-DAG: context_count = 0 : i32
// CHECK-DAG: allocation_site_count = 0 : i32
// COUNT1-COUNT-2: vrc.static_device_resource_context_plan
// COUNT1-NOT: vrc.static_device_resource_context_plan

module attributes {
  vrc.static_device_resource_discovery = {schema_version = 1 : i32, contexts = [
    {allocation_site = {function = @helper, occurrence = 0 : i32, primitive = "clCreateBuffer"}, call_path = [{caller = @entry, callee = @helper, occurrence = 1 : i32}], context_id = 1 : i32, root = @entry},
    {allocation_site = {function = @direct, occurrence = 0 : i32, primitive = "udonclCreateBufferForQueue"}, call_path = [{caller = @entry, callee = @direct, occurrence = 0 : i32}], context_id = 2 : i32, root = @entry},
    {allocation_site = {function = @helper, occurrence = 0 : i32, primitive = "clCreateBuffer"}, call_path = [{caller = @entry, callee = @helper, occurrence = 0 : i32}], context_id = 0 : i32, root = @entry}
  ]}
} {
}

// -----

module attributes {
  vrc.static_device_resource_discovery = {schema_version = 1 : i32, contexts = []}
} {
}
